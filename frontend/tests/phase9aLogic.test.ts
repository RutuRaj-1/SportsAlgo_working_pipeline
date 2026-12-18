// Phase 9A frontend logic tests (T1–T30 that do not need a browser). Browser checks live in e2e/.
import assert from 'node:assert/strict'
import test from 'node:test'

import {
  accuracyDisplay,
  identitySetupState,
  listState,
  overviewMetricGroups,
  RECOGNITION_CUE_SUPPORT,
  rosterState,
} from '../src/lib/overviewModel.ts'
import {
  canonicalLabel,
  canonicalStateLabel,
  classifyIdentifier,
  formatMediaSeconds,
  formatScore,
  isRosterVerified,
  proposalLabel,
  trackletLabel,
} from '../src/lib/identityLabels.ts'
import {
  buildWorkflowRequest,
  DEFAULT_WORKFLOW_FORM,
  isWorkflowTerminal,
  PROCESSING_PROFILES,
  recallActiveWorkflow,
  rememberActiveWorkflow,
  selectWorkflowToShow,
  stageDisplay,
  workflowActions,
} from '../src/lib/workflowState.ts'
import { createPoller, createRequestGuard, type Scheduler } from '../src/lib/poller.ts'
import {
  buildPlanRequest,
  confirmGate,
  createPendingSubmission,
  describePlan,
  interpretBatch,
  loadPending,
  newSelection,
  REVIEW_ACTION_SEMANTICS,
  removePending,
  savePending,
  selectionKey,
  toggleExclusion,
} from '../src/lib/reviewSession.ts'
import { appearanceSeekTargets, currentOutput, gapSeekTargets, isVerifiedClock, outputStatus, VIDEO_MODES } from '../src/lib/videoModes.ts'
import { prepareMerge, prepareRevoke, prepareSplit, preparedIsCurrent } from '../src/lib/identityOps.ts'
import { requireReviewerName, reviewerNameProblem } from '../src/lib/reviewerName.ts'
import type { GroupReviewPlan, MatchOverview, WorkflowStatusView } from '../src/types/index.ts'

// ------------------------------------------------------------------ fixtures (isolated test data only)
const overview = (patch: Partial<MatchOverview> = {}): MatchOverview => ({
  schema_version: '1.0.0', match_id: 'match_1', match: {}, source_video: { available: true },
  cv_jobs: [], selected_job_id: 'job_1', job_selection: 'LATEST_COMPLETED_CV_JOB',
  semantics: { machine_vs_canonical: '', scores: '', accuracy: '' },
  workflow: { status: 'NONE' }, workflow_count: 0,
  canonical: { canonical_revision: 'rev1', projection_source: 'PERSISTED', projection_status: 'READY', human_authorised_identity_count: 4,
    identities_by_state: { PROVISIONAL: 4 }, verified_roster_identity_count: 0, ambiguous_identities: [], active_cannot_links: 3 },
  projection_consistency: { status: 'CONSISTENT' },
  tracklets: { total: 204, evidence_eligible: 120, evidence_ineligible: 84, evidence_status_counts: {}, evidence_stale: false,
    canonically_associated: 9, canonically_unresolved: 195, synthetic_flag_available: true },
  machine_proposals: { authoritative: false, runs: [], current_proposal_run_ids: ['gpr_1'], selected_proposal_run_id: 'gpr_1',
    selected_run_freshness: 'CURRENT', proposal_group_count: 9, groups_by_status: { PROPOSED: 4, REVIEW_REQUIRED: 5 },
    review_required_group_count: 5, machine_associated_tracklets: 21, machine_unresolved_tracklets: 183, unresolved_by_reason: null,
    suspicious_tracklet_counts: 'NOT_COMPUTED_FOR_RUN', note: '' },
  review: { selected_proposal_run_id: 'gpr_1', review_state_counts: { UNREVIEWED: 9 } as any, pending_group_reviews: 9,
    batches: { total: 0, by_status: {}, needing_attention: [] } },
  videos: null,
  evaluation: { ground_truth_datasets: 0, frozen_datasets: 0, evaluation_runs: 0, real_match_reid_accuracy: 'NOT_MEASURED' },
  ...patch,
})

const metric = (groups: ReturnType<typeof overviewMetricGroups>, id: string) =>
  groups.flatMap((g) => g.metrics.map((m) => ({ ...m, group: g.id }))).find((m) => m.id === id)!

function plan(patch: Partial<GroupReviewPlan> = {}): GroupReviewPlan {
  return {
    plan_id: 'rpl_1', authoritative: false, plan_status: 'READY', committable: true,
    source: { match_id: 'match_1', job_id: 'job_1', kind: 'PROPOSAL_GROUP', proposal_run_id: 'gpr_1', proposal_group_id: 'pg_1',
      proposal_label: 'G002', proposal_content_sha256: 'c'.repeat(64) },
    canonical_revision: 'r'.repeat(64),
    selection: { selected_tracklets: [{ tracklet_id: 'trk_0004' }, { tracklet_id: 'trk_0178' }, { tracklet_id: 'trk_0438' }] as any,
      excluded_tracklets: [], proposal_members: ['trk_0004', 'trk_0178', 'trk_0438'], persisted_exclusions: [] },
    relationships: { selected: [], competing: [], not_selected: [] },
    components: [['trk_0004', 'trk_0178', 'trk_0438']], component_count: 1, existing_canonical_memberships: [],
    operations: [{ index: 0, event_type: 'link_tracklets', subject_tracklet_id: 'trk_0178', object_tracklet_id: 'trk_0438',
      relationship_id: 'pe_1', relationship_source: 'PROPOSAL', existing_identities: [], effect: 'LINKS_UNASSIGNED',
      idempotency_key: 'grb:x:op000', status: 'PLANNED' }],
    resulting_identity: { allocation: 'NEW_IDENTITY', canonical_identity_id: null, display_player_number: null,
      simulated_state: 'PROVISIONAL', simulated_member_tracklet_ids: ['trk_0004', 'trk_0178', 'trk_0438'],
      simulated_conflicts: [], simulated_warnings: [], trusted_after_commit: true },
    validation: { constraints_checked: ['WHOLE_COMPONENT_SIMULATION'], status: 'READY', blocking_conflicts: [], projection_issues: [],
      new_warnings: [], unacknowledged_warnings: [] },
    unresolved_after_commit: { relationships: [], competing_relationships: [], excluded_tracklets: [] },
    review_state: null,
    ...patch,
  }
}

const selection = () => newSelection({ matchId: 'match_1', jobId: 'job_1', proposalRunId: 'gpr_1', proposalGroupId: 'pg_1',
  memberIds: ['trk_0004', 'trk_0178', 'trk_0438'] })

function memoryStorage() {
  const data = new Map<string, string>()
  return { getItem: (k: string) => data.get(k) ?? null, setItem: (k: string, v: string) => void data.set(k, v), removeItem: (k: string) => void data.delete(k) }
}

function manualScheduler() {
  const queue: Array<{ fn: () => void; ms: number; id: number }> = []
  let id = 0
  const scheduler: Scheduler = {
    setTimeout: (fn, ms) => { id += 1; queue.push({ fn, ms, id }); return id },
    clearTimeout: (h) => { const i = queue.findIndex((q) => q.id === h); if (i >= 0) queue.splice(i, 1) },
  }
  return { scheduler, queue, runNext: async () => { const next = queue.shift(); next?.fn(); await new Promise((r) => setTimeout(r, 0)) } }
}

const flush = () => new Promise((r) => setTimeout(r, 0))

// ------------------------------------------------------------------ T1, T28: dashboard counts and accuracy
test('T1 dashboard counts come from backend fields with their own denominators', () => {
  const groups = overviewMetricGroups(overview())
  assert.deepEqual(groups.map((g) => g.id), ['tracking', 'machine', 'canonical', 'review', 'evaluation'])
  assert.equal(metric(groups, 'tracklets_total').value, 204)
  assert.equal(metric(groups, 'evidence_eligible').value, 120)
  assert.equal(metric(groups, 'evidence_eligible').denominator, 204)
  assert.equal(metric(groups, 'machine_associated').value, 21)
  assert.equal(metric(groups, 'machine_unresolved').value, 183)
  assert.equal(metric(groups, 'proposal_groups').group, 'machine')          // never in the human-reviewed group
  assert.equal(metric(groups, 'canonical_identities').value, 4)
  assert.equal(metric(groups, 'canonical_associated').value, 9)
  assert.equal(metric(groups, 'canonical_unresolved').value, 195)
  assert.equal(metric(groups, 'pending_reviews').denominator, 9)
  // no metric anywhere counts players from tracklets or labels proposal coverage as accuracy
  const labels = groups.flatMap((g) => g.metrics.map((m) => m.label.toLowerCase()))
  assert.ok(!labels.some((l) => l.includes('players')))
  assert.equal(metric(groups, 'accuracy').value, 'NOT_MEASURED')
})

test('T28 accuracy is NOT_MEASURED unless the backend reports a measured value', () => {
  assert.equal(accuracyDisplay(overview()), 'NOT_MEASURED')
  assert.equal(accuracyDisplay(null), 'NOT_MEASURED')
  assert.equal(accuracyDisplay({ evaluation: { real_match_reid_accuracy: '' } as any }), 'NOT_MEASURED')
})

// ------------------------------------------------------------------ T2, T21, T22: identifier levels
test('T2 tracklet, proposal and canonical identifiers are classified and labelled distinctly', () => {
  assert.equal(classifyIdentifier('trk_0178'), 'TRACKLET')
  assert.equal(classifyIdentifier('pg_c4ff51ac86917b11'), 'PROPOSAL_GROUP')
  assert.equal(classifyIdentifier('G002'), 'PROPOSAL_GROUP')
  assert.equal(classifyIdentifier('gpr_52ac461937ff3e427c3c'), 'PROPOSAL_RUN')
  assert.equal(classifyIdentifier('cid_d34b55276d17a4d1bbc1d9d1'), 'CANONICAL_IDENTITY')
  assert.equal(trackletLabel('trk_0178'), 'Track 178')
  assert.ok(!trackletLabel('trk_0178').includes('P'))
  assert.match(proposalLabel('G002', 'gpr_52ac461937ff3e427c3c'), /machine proposal/)
  assert.equal(canonicalLabel(1), 'P1')
  assert.equal(canonicalLabel(null), 'Unresolved')
  assert.equal(canonicalLabel(0), 'Unresolved')
  assert.equal(formatScore(0.8031), '0.803 (uncalibrated)')
  assert.ok(!formatScore(0.8031).includes('%'))
})

test('T21 canonical labels depend only on the backend display number, not order or membership', () => {
  const before = [{ cid: 'cid_a', n: 1 }, { cid: 'cid_b', n: 2 }]
  const afterMembershipChange = [{ cid: 'cid_b', n: 2 }, { cid: 'cid_a', n: 1 }]   // re-sorted, more members
  const label = (rows: typeof before) => Object.fromEntries(rows.map((r) => [r.cid, canonicalLabel(r.n)]))
  assert.deepEqual(label(before), label(afterMembershipChange))
})

test('T22 PROVISIONAL is never displayed as roster-verified', () => {
  assert.equal(isRosterVerified({ state: 'PROVISIONAL', roster_player_id: null }), false)
  assert.equal(isRosterVerified({ state: 'PROVISIONAL', roster_player_id: 'plr_x' }), false)
  assert.equal(isRosterVerified({ state: 'VERIFIED', roster_player_id: 'plr_x' }), true)
  assert.match(canonicalStateLabel('PROVISIONAL'), /not roster-verified/)
  assert.equal(canonicalStateLabel('VERIFIED'), 'Roster-verified')
})

// ------------------------------------------------------------------ T3, T29: list states and empty roster
test('T3 uninitialised identity state is distinct from empty and filtered-empty', () => {
  assert.equal(listState({ initialised: false, total: 0, filterActive: false }), 'UNINITIALISED')
  assert.equal(listState({ initialised: true, total: 0, filterActive: false }), 'EMPTY')
  assert.equal(listState({ initialised: true, total: 0, filterActive: true }), 'FILTERED_EMPTY')
  assert.equal(listState({ initialised: true, total: 4, filterActive: true }), 'ROWS')
  assert.equal(identitySetupState(overview({ selected_job_id: null, source_video: { available: false } })).state, 'NO_VIDEO')
  assert.equal(identitySetupState(overview({ selected_job_id: null })).state, 'NO_CV_JOB')
  assert.equal(identitySetupState(overview({ machine_proposals: null })).state, 'NO_PROPOSALS')
  assert.equal(identitySetupState(overview({ projection_consistency: { status: 'RECOVERY_REQUIRED' } })).state, 'PROJECTION_RECOVERY_REQUIRED')
  assert.equal(identitySetupState(overview()).state, 'READY')
})

test('T29 an empty roster is a valid configuration and unsupported cues are explicit', () => {
  assert.equal(rosterState({ initialized: true, players: [] }), 'EMPTY_ROSTER')
  assert.equal(rosterState({ initialized: false, players: [] }), 'NOT_INITIALISED')
  assert.equal(rosterState({ initialized: true, players: [{}] }), 'CONFIGURED')
  const notImplemented = RECOGNITION_CUE_SUPPORT.filter((c) => c.status === 'NOT_IMPLEMENTED').map((c) => c.cue)
  assert.ok(notImplemented.some((c) => /OCR/.test(c)) && notImplemented.some((c) => /Team/.test(c)) && notImplemented.some((c) => /Camera/.test(c)))
})

// ------------------------------------------------------------------ T4–T7: workflow state and polling
const wf = (patch: Partial<WorkflowStatusView> = {}): WorkflowStatusView => ({
  workflow_id: 'wf_1', match_id: 'match_1', status: 'RUNNING', stage: 'RECONCILIATION_RUNNING', processing_profile: 'APPEARANCE_ONLY',
  source_job_id: 'job_1', outputs: {}, failure: null, review_readiness: null, completed_stages: [], retry_eligible: false,
  outputs_ready: false, outputs_freshness: 'NOT_APPLICABLE', created_at: '2026-12-18T10:00:00Z', stages: [
    { stage: 'PREFLIGHT', status: 'COMPLETED', duration_seconds: 0 },
    { stage: 'EVIDENCE_RUNNING', status: 'SKIPPED', outcome: 'REUSED_COMPLETED' },
    { stage: 'RECONCILIATION_RUNNING', status: 'RUNNING', started_at: '2026-12-18T10:00:05Z', progress: 'INDETERMINATE' },
    { stage: 'GROUPING_RUNNING', status: 'PENDING' },
  ], ...patch,
})

test('T4 workflow submission body uses the conservative appearance-only default and real stage status', () => {
  assert.deepEqual(buildWorkflowRequest(DEFAULT_WORKFLOW_FORM),
    { processing_profile: 'APPEARANCE_ONLY', grouping_profile: 'CONSERVATIVE', render: { enabled: true, scale: 1 } })
  assert.deepEqual(buildWorkflowRequest({ ...DEFAULT_WORKFLOW_FORM, sourceJobId: 'job_1' }).source_job_id, 'job_1')
  assert.ok(PROCESSING_PROFILES.filter((p) => p.id.startsWith('EXPERIMENTAL')).every((p) => p.experimental))
  const w = wf()
  const [pre, ev, rec, grp] = w.stages.map((s) => stageDisplay(w, s, '2026-12-18T10:00:35Z'))
  assert.equal(pre.status, 'COMPLETED')
  assert.equal(ev.status, 'REUSED')
  assert.equal(rec.status, 'RUNNING')
  assert.equal(rec.indeterminate, true)                 // no backend percentage -> no fabricated progress
  assert.equal(rec.progressPct, null)
  assert.equal(rec.elapsedSeconds, 30)                  // from real timestamps
  assert.equal(grp.status, 'NOT_STARTED')
  const withPct = stageDisplay(w, { stage: 'RECONCILIATION_RUNNING', status: 'RUNNING', child_progress_pct: 42 }, '2026-12-18T10:00:35Z')
  assert.equal(withPct.progressPct, 42)
  assert.equal(withPct.indeterminate, false)
  const waiting = stageDisplay(wf({ stage: 'GROUPING_RUNNING' }), { stage: 'GROUPING_RUNNING', status: 'PENDING' }, '2026-12-18T10:00:35Z')
  assert.equal(waiting.status, 'WAITING')
})

test('T5 the watched workflow is recovered after a refresh from storage plus backend state', () => {
  const storage = memoryStorage()
  rememberActiveWorkflow(storage, 'match_1', 'wf_2')
  rememberActiveWorkflow(storage, 'match_2', 'wf_9')
  assert.equal(recallActiveWorkflow(storage, 'match_1'), 'wf_2')
  const list = [wf({ workflow_id: 'wf_1', status: 'COMPLETED', created_at: '1' }), wf({ workflow_id: 'wf_2', status: 'FAILED', created_at: '2' }),
    wf({ workflow_id: 'wf_3', status: 'RUNNING', created_at: '3' })]
  assert.equal(selectWorkflowToShow(list, 'wf_2')?.workflow_id, 'wf_2')
  assert.equal(selectWorkflowToShow(list, 'wf_missing')?.workflow_id, 'wf_3')   // newest running
  assert.equal(selectWorkflowToShow([], null), null)
})

test('T6 failed and interrupted stages and retry eligibility come from the backend', () => {
  const failed = wf({ status: 'FAILED', retry_eligible: true, failure: { code: 'RENDERING_FAILED', message: 'x', retry_eligible: true },
    stages: [{ stage: 'PREVIEW_RENDERING', status: 'FAILED' }] })
  assert.equal(stageDisplay(failed, failed.stages[0], 'z').status, 'FAILED')
  assert.deepEqual(workflowActions(failed), { canRetry: true, canCancel: false, retryReason: null })
  const blocked = wf({ status: 'FAILED', retry_eligible: false, failure: { code: 'INPUT_BLOCKED', message: 'Input Analysis reports BLOCKED inputs.' } })
  assert.equal(workflowActions(blocked).canRetry, false)
  assert.match(String(workflowActions(blocked).retryReason), /BLOCKED/)
  const recovery = wf({ status: 'RECOVERY_REQUIRED', stages: [{ stage: 'GROUPING_RUNNING', status: 'FAILED' }] })
  assert.equal(stageDisplay(recovery, recovery.stages[0], 'z').status, 'INTERRUPTED')
  const cancelled = wf({ status: 'CANCELLED', stage: 'GROUPING_RUNNING', stages: [{ stage: 'GROUPING_RUNNING', status: 'RUNNING' }] })
  assert.equal(stageDisplay(cancelled, cancelled.stages[0], 'z').status, 'CANCELLED')
  const stale = wf({ status: 'COMPLETED', outputs_freshness: 'STALE', stages: [{ stage: 'PROPOSALS_READY', status: 'COMPLETED' }] })
  assert.equal(stageDisplay(stale, stale.stages[0], 'z').status, 'STALE')
  assert.ok(isWorkflowTerminal('COMPLETED') && isWorkflowTerminal('CANCELLED') && !isWorkflowTerminal('RUNNING'))
  assert.equal(workflowActions(wf()).canCancel, true)
})

test('T4/T7 polling: one request in flight, stops on terminal state and on unmount (stop)', async () => {
  const { scheduler, queue, runNext } = manualScheduler()
  const statuses = ['RUNNING', 'RUNNING', 'COMPLETED']
  const seen: string[] = []
  let calls = 0
  const poller = createPoller<{ status: string }>({
    fetch: async () => ({ status: statuses[calls++] }), isTerminal: (v) => v.status === 'COMPLETED',
    onData: (v) => seen.push(v.status), scheduler, intervalMs: 1000,
  })
  poller.start()
  await flush()
  assert.equal(calls, 1)
  poller.start()                                        // no duplicate session / overlapping request
  await flush()
  assert.equal(calls, 1)
  await runNext()
  await runNext()
  assert.deepEqual(seen, ['RUNNING', 'RUNNING', 'COMPLETED'])
  assert.equal(poller.isRunning(), false)
  assert.equal(queue.length, 0)                         // terminal -> nothing scheduled

  // T7: stop() (component unmount) aborts the in-flight request and ignores its late result
  let resolveLate: (v: { status: string }) => void = () => undefined
  let aborted = false
  const late: string[] = []
  const p2 = createPoller<{ status: string }>({
    fetch: (signal) => { signal.addEventListener('abort', () => { aborted = true }); return new Promise((r) => { resolveLate = r }) },
    isTerminal: () => false, onData: (v) => late.push(v.status), scheduler, intervalMs: 1000,
  })
  p2.start()
  await flush()
  p2.stop()
  resolveLate({ status: 'RUNNING' })
  await flush()
  assert.equal(aborted, true)
  assert.deepEqual(late, [])
  assert.equal(queue.length, 0)
})

test('T4 polling backs off on network failures and reports them', async () => {
  const { scheduler, queue, runNext } = manualScheduler()
  const failures: number[] = []
  let n = 0
  const poller = createPoller({
    fetch: async () => { n += 1; if (n < 3) throw new Error('network down'); return { status: 'COMPLETED' } },
    isTerminal: () => true, onData: () => undefined, onError: (_e, count) => failures.push(count), scheduler, intervalMs: 1000,
  })
  poller.start()
  await flush()
  assert.equal(queue[0].ms, 2000)
  await runNext()
  assert.equal(queue[0].ms, 4000)
  await runNext()
  assert.deepEqual(failures, [1, 2])
  assert.equal(poller.isRunning(), false)
})

test('T8 stale responses after switching match are discarded', () => {
  const guard = createRequestGuard()
  const first = guard.begin('match_1')
  const second = guard.begin('match_2')
  assert.equal(guard.isCurrent(first), false)
  assert.equal(guard.isCurrent(second), true)
  guard.invalidate()
  assert.equal(guard.isCurrent(second), false)
})

// ------------------------------------------------------------------ T10–T20: group review
test('T10 selection and exclusion are session-only and feed the read-only plan request', () => {
  let sel = selection()
  sel = toggleExclusion(sel, 'trk_0438')
  const req = buildPlanRequest(sel)
  assert.deepEqual(req.selected_tracklet_ids, ['trk_0004', 'trk_0178'])
  assert.equal((req as any).idempotency_key, undefined)   // a plan request is never authoritative
  sel = toggleExclusion(sel, 'trk_0438')
  assert.deepEqual(buildPlanRequest(sel).selected_tracklet_ids, ['trk_0004', 'trk_0178', 'trk_0438'])
  assert.equal(toggleExclusion(sel, 'trk_9999'), sel)       // non-members ignored
  const persisted = newSelection({ matchId: 'm', jobId: 'j', proposalRunId: 'r', proposalGroupId: 'g', memberIds: ['a', 'b'] }, ['b'])
  assert.deepEqual(persisted.excludedIds, ['b'])
})

test('T11 a disconnected selection is reported and never committable', () => {
  const disconnected = plan({ plan_status: 'DISCONNECTED_SELECTION', committable: false, operations: [],
    components: [['trk_0004'], ['trk_0438']] })
  const d = describePlan(disconnected)
  assert.equal(d.validity, 'DISCONNECTED')
  assert.deepEqual(d.components, [['trk_0004'], ['trk_0438']])
  assert.match(d.headline, /No bridging link is invented/)
  const sel = selection()
  assert.ok(confirmGate({ reviewer: 'Reviewer A', plan: disconnected, planSelectionKey: selectionKey(sel), currentSelectionKey: selectionKey(sel), inFlight: false })
    .includes('PLAN_NOT_COMMITTABLE'))
})

test('T12 whole-group conflicts from the backend refuse the plan; nothing client-side overrides them', () => {
  const blocked = plan({ plan_status: 'BLOCKED', committable: false, validation: { ...plan().validation, status: 'BLOCKED',
    blocking_conflicts: [{ type: 'CANNOT_LINK_VIOLATION', tracklets: [{ tracklet_id: 'trk_0004' }, { tracklet_id: 'trk_0438' }] } as any] } })
  const d = describePlan(blocked)
  assert.equal(d.validity, 'REFUSED')
  assert.deepEqual(d.blockingConflictTypes, ['CANNOT_LINK_VIOLATION'])
  const sel = { ...selection(), acknowledgeWarnings: true }   // acknowledgement never unblocks a hard conflict
  assert.ok(confirmGate({ reviewer: 'Reviewer A', plan: blocked, planSelectionKey: selectionKey(sel), currentSelectionKey: selectionKey(sel), inFlight: false })
    .includes('PLAN_NOT_COMMITTABLE'))
})

test('T13 an explicit reviewer name is required; nothing invents one', () => {
  const sel = selection()
  const key = selectionKey(sel)
  assert.ok(confirmGate({ reviewer: '', plan: plan(), planSelectionKey: key, currentSelectionKey: key, inFlight: false }).includes('REVIEWER_REQUIRED'))
  assert.ok(confirmGate({ reviewer: '   ', plan: plan(), planSelectionKey: key, currentSelectionKey: key, inFlight: false }).includes('REVIEWER_REQUIRED'))
  assert.deepEqual(confirmGate({ reviewer: 'Reviewer A', plan: plan(), planSelectionKey: key, currentSelectionKey: key, inFlight: false }), [])
  assert.ok(reviewerNameProblem(''))
  assert.throws(() => requireReviewerName(''), /name required/)
  assert.equal(requireReviewerName(' Ruturaj '), 'Ruturaj')
})

test('T14 confirmation needs a current backend plan for exactly the selected tracklets', () => {
  let sel = selection()
  const key = selectionKey(sel)
  assert.ok(confirmGate({ reviewer: 'Reviewer A', plan: null, planSelectionKey: null, currentSelectionKey: key, inFlight: false }).includes('PLAN_REQUIRED'))
  sel = toggleExclusion(sel, 'trk_0438')                  // selection changed after planning
  assert.ok(confirmGate({ reviewer: 'Reviewer A', plan: plan(), planSelectionKey: key, currentSelectionKey: selectionKey(sel), inFlight: false })
    .includes('PLAN_OUTDATED'))
  const stale = plan({ plan_status: 'STALE_PROPOSAL', committable: false })
  assert.ok(confirmGate({ reviewer: 'Reviewer A', plan: stale, planSelectionKey: key, currentSelectionKey: key, inFlight: false }).includes('PROPOSAL_STALE'))
  const d = describePlan(plan())
  assert.equal(d.createsNewIdentity, true)
  assert.deepEqual(d.associatedTrackletIds, ['trk_0004', 'trk_0178', 'trk_0438'])
})

test('T15 exact retries reuse the same idempotency key and body (also after a refresh)', () => {
  const storage = memoryStorage()
  const p = createPendingSubmission({ selection: selection(), plan: plan(), reviewer: ' Reviewer A ', key: 'grb-fixed-key-0001', nowIso: 'now' })
  assert.equal(p.request.idempotency_key, 'grb-fixed-key-0001')
  assert.equal(p.request.reviewer, 'Reviewer A')
  assert.equal(p.request.expected_canonical_revision, 'r'.repeat(64))
  assert.equal(p.request.expected_proposal_content_sha256, 'c'.repeat(64))
  savePending(storage, p)
  const [restored] = loadPending(storage, 'match_1')              // "after refresh"
  assert.deepEqual(restored.request, p.request)                 // identical body, identical key
  assert.deepEqual(loadPending(storage, 'match_other'), [])
  removePending(storage, 'grb-fixed-key-0001')
  assert.deepEqual(loadPending(storage, 'match_1'), [])
})

test('T16 a submission in flight or an unresolved pending batch blocks another submission', () => {
  const sel = selection()
  const key = selectionKey(sel)
  assert.ok(confirmGate({ reviewer: 'Reviewer A', plan: plan(), planSelectionKey: key, currentSelectionKey: key, inFlight: true }).includes('SUBMISSION_IN_FLIGHT'))
  assert.ok(confirmGate({ reviewer: 'Reviewer A', plan: plan(), planSelectionKey: key, currentSelectionKey: key, inFlight: false, hasUnresolvedPending: true })
    .includes('PENDING_SUBMISSION_UNRESOLVED'))
})

test('T17 PARTIALLY_COMMITTED keeps the request for an exact retry and never claims total failure', () => {
  const v = interpretBatch({ batch_status: 'PARTIALLY_COMMITTED', committed_event_ids: ['ide_1'], pending_operation_count: 1 } as any)
  assert.equal(v.nextAction, 'RETRY_SAME_REQUEST')
  assert.equal(v.keepPending, true)
  assert.equal(v.committedCount, 1)
  assert.equal(v.pendingCount, 1)
  assert.equal(v.refreshAuthoritativeState, true)
  assert.match(v.message, /not atomic/)
  assert.ok(!/failed/i.test(v.title))
  assert.equal(interpretBatch({ batch_status: 'ALREADY_COMMITTED', committed_event_ids: ['ide_1', 'ide_2'] } as any).keepPending, false)
})

test('T18 STALE_REVIEW_PLAN invalidates the plan and requires a fresh plan and confirmation', () => {
  const v = interpretBatch({ batch_status: 'STALE_REVIEW_PLAN', code: 'STALE_CANONICAL_REVISION', committed_event_ids: [] } as any)
  assert.equal(v.nextAction, 'REBUILD_PLAN')
  assert.equal(v.invalidatePlan, true)
  assert.equal(v.keepPending, false)                    // never auto-resubmitted
  assert.equal(interpretBatch({ batch_status: 'STALE_REVIEW_PLAN', code: 'STALE_PROPOSAL', committed_event_ids: [] } as any).nextAction, 'REGENERATE_PROPOSALS')
  assert.equal(interpretBatch({ batch_status: 'REFUSED', code: 'PLAN_BLOCKED', committed_event_ids: [] } as any).tone, 'error')
})

test('T19 RECOVERY_REQUIRED reports committed decisions and the projection recovery path', () => {
  const v = interpretBatch({ batch_status: 'RECOVERY_REQUIRED', committed_event_ids: ['ide_1'], projection_status: 'RECOVERY_REQUIRED' } as any)
  assert.equal(v.nextAction, 'RECOVER_PROJECTIONS')
  assert.equal(v.committedCount, 1)
  assert.match(v.message, /committed/)
})

test('T20 exclusion, rejection and deferral are non-authoritative; only DIFFERENT_PERSON creates a cannot-link', () => {
  const nonAuthoritative = ['EXCLUDE', 'SAVE_EXCLUSION', 'REJECT_PROPOSAL', 'REJECT_RELATIONSHIP', 'DEFER'] as const
  for (const a of nonAuthoritative) {
    assert.equal(REVIEW_ACTION_SEMANTICS[a].authoritative, false, a)
    assert.equal(REVIEW_ACTION_SEMANTICS[a].createsCannotLink, false, a)
  }
  assert.equal(REVIEW_ACTION_SEMANTICS.DIFFERENT_PERSON.createsCannotLink, true)
  assert.match(REVIEW_ACTION_SEMANTICS.DIFFERENT_PERSON.route, /different-person/)
  const req = buildPlanRequest(toggleExclusion(selection(), 'trk_0178'))
  assert.ok(!JSON.stringify(req).includes('cannot_link'))
})

// ------------------------------------------------------------------ T23–T26: media, seeking and video modes
test('T23/T24 seek targets use backend media-clock seconds and report the clock status', () => {
  const targets = appearanceSeekTargets({ tracklet_id: 'trk_0178', first_genuine_seconds: 11.6, last_genuine_seconds: 27.366667 }, true)
  assert.deepEqual(targets.map((t) => t.seconds), [10.6, 11.6, 27.366667])
  assert.ok(targets.every((t) => t.clockVerified))
  const gap = gapSeekTargets({ from_last_genuine_seconds: 27.366667, to_first_genuine_seconds: 55.033333 }, true)
  assert.equal(gap.before?.seconds, 27.366667)
  assert.equal(gap.after?.seconds, 55.033333)
  assert.deepEqual(appearanceSeekTargets({ tracklet_id: 'x', first_genuine_seconds: null, last_genuine_seconds: null }, true), [])
  assert.equal(isVerifiedClock('DECODER_PTS_VERIFIED'), true)
  assert.equal(isVerifiedClock('NOMINAL_FPS_UNVERIFIED'), false)
  assert.equal(formatMediaSeconds(55.033333), '0:55.0')
  assert.equal(formatMediaSeconds(null), '—')
})

test('T25/T26 video modes stay distinct and stale outputs are never shown as current', () => {
  assert.deepEqual(Object.keys(VIDEO_MODES), ['RAW', 'PROPOSED', 'CANONICAL'])
  assert.match(VIDEO_MODES.PROPOSED.description, /Not authoritative/)
  const rows = [
    { render_id: 'rv_old', mode: 'CANONICAL', integrity_status: 'VERIFIED', freshness: { status: 'STALE', changed_dependencies: ['canonical_revision'] }, is_current: false, created_at: '1' },
    { render_id: 'rv_p', mode: 'PROPOSED', proposal_run_id: 'gpr_1', integrity_status: 'VERIFIED', freshness: { status: 'CURRENT', changed_dependencies: [] }, is_current: true, created_at: '2' },
    { render_id: 'rv_bad', mode: 'RAW', integrity_status: 'CORRUPT', freshness: { status: 'CURRENT', changed_dependencies: [] }, is_current: true, created_at: '3' },
  ] as any
  assert.equal(outputStatus(rows[0]), 'STALE')
  assert.equal(outputStatus(rows[1]), 'CURRENT')
  assert.equal(outputStatus(rows[2]), 'CORRUPT')
  assert.equal(currentOutput(rows, 'CANONICAL'), null)
  assert.equal(currentOutput(rows, 'PROPOSED', 'gpr_1')?.render_id, 'rv_p')
  assert.equal(currentOutput(rows, 'PROPOSED', 'gpr_other'), null)
})

// ------------------------------------------------------------------ canonical operations
test('identity operations keep one key and revision from preview to commit', () => {
  const base = { jobId: 'job_1', reviewer: 'Reviewer A', expectedRevision: 'rev1', key: 'ide-key-0001' }
  const merge = prepareMerge({ ...base, canonicalIdentityId: 'cid_a', otherCanonicalIdentityId: 'cid_b', numbers: [3, 1] })
  assert.equal(merge.payload.event_type, 'merge_identities')
  assert.match(merge.summary, /P1\) survives/)
  assert.equal(merge.destructive, true)
  const split = prepareSplit({ ...base, canonicalIdentityId: 'cid_a', displayNumber: 3, departingTrackletIds: ['trk_0786'] })
  assert.deepEqual(split.payload.departing_members, [{ tracklet_id: 'trk_0786' }])
  const revoke = prepareRevoke({ ...base, eventId: 'ide_x', eventType: 'link_tracklets', subjectTrackletId: 'trk_0448' })
  assert.equal(revoke.payload.revokes_event_id, 'ide_x')
  assert.equal(preparedIsCurrent(merge, 'rev1'), true)
  assert.equal(preparedIsCurrent(merge, 'rev2'), false)   // a changed revision requires a new preview
})

// ------------------------------------------------------------------ T9, T27: API client (mocked fetch)
import { ApiError, fetchProposalGroups, fetchTrackletEvidence, startWorkflow } from '../src/services/api.ts'

function mockFetch(replies: Array<{ status: number; body: any }>) {
  const calls: string[] = []
  const original = globalThis.fetch
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    calls.push(`${init?.method || 'GET'} ${String(input)}`)
    const next = replies.shift()
    if (!next) throw new TypeError('network down')
    return new Response(JSON.stringify(next.body), { status: next.status, headers: { 'Content-Type': 'application/json' } })
  }) as typeof fetch
  return { calls, restore: () => (globalThis.fetch = original) }
}

test('T9 proposal queue pages are requested from the server with limit/offset and status filters', async () => {
  const { calls, restore } = mockFetch([
    { status: 200, body: { total: 520, limit: 25, offset: 500, groups: [], unresolved_tracklets: 3, freshness: { status: 'CURRENT', changed_dependencies: [] } } },
  ])
  try {
    const page = await fetchProposalGroups('match_1', 'gpr_1', { status: 'REVIEW_REQUIRED', limit: 25, offset: 500 })
    assert.equal(page.total, 520)
    assert.equal(calls[0], 'GET /api/matches/match_1/identity/grouping-proposals/runs/gpr_1/groups?status=REVIEW_REQUIRED&limit=25&offset=500')
  } finally {
    restore()
  }
})

test('T27 missing evidence and API errors surface as coded errors, never substituted data', async () => {
  const { restore } = mockFetch([
    { status: 404, body: { detail: "Tracklet 'trk_0999' does not exist in job 'job_1' (Stage 9)." } },
    { status: 409, body: { detail: { code: 'WORKFLOW_PREFLIGHT_BLOCKED', preflight: { status: 'BLOCKED', blocking_codes: ['MISSING_SOURCE_VIDEO'] } } } },
  ])
  try {
    await assert.rejects(fetchTrackletEvidence('match_1', 'job_1', 999), (e: unknown) => e instanceof ApiError && e.status === 404)
    await assert.rejects(startWorkflow('match_1', { processing_profile: 'APPEARANCE_ONLY' }), (e: unknown) =>
      e instanceof ApiError && e.code === 'WORKFLOW_PREFLIGHT_BLOCKED' && e.body.preflight.blocking_codes[0] === 'MISSING_SOURCE_VIDEO')
  } finally {
    restore()
  }
})

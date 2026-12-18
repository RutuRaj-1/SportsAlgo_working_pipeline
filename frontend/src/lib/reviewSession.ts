// Phase 9A: group-level review session logic. The backend plan (whole-component simulation) is the only safety
// check; this module never decides group validity from client-side pair comparisons. It manages the selection, the
// gate in front of an authoritative submission, stable idempotency for exact retries, and outcome interpretation.
import type {
  GroupReviewBatchResult,
  GroupReviewCommitRequest,
  GroupReviewPlan,
  GroupReviewRequest,
} from '../types'

// -------------------------------------------------------------------------------------------------------------
// Selection
// -------------------------------------------------------------------------------------------------------------
export interface ReviewSelection {
  matchId: string
  jobId: string
  proposalRunId: string
  proposalGroupId: string
  /** Proposal members in chronological order (from the proposal timeline). */
  memberIds: string[]
  /** Session-only exclusions (not persisted, never a cannot-link). */
  excludedIds: string[]
  /** Explicit human links (pairs) the reviewer added with visual evidence; never generated automatically. */
  additionalLinks: Array<[string, string]>
  acknowledgeWarnings: boolean
}

export function newSelection(args: Omit<ReviewSelection, 'excludedIds' | 'additionalLinks' | 'acknowledgeWarnings'>,
                             persistedExclusions: string[] = []): ReviewSelection {
  return {
    ...args,
    excludedIds: args.memberIds.filter((id) => persistedExclusions.includes(id)),
    additionalLinks: [],
    acknowledgeWarnings: false,
  }
}

export function selectedIds(sel: ReviewSelection): string[] {
  return sel.memberIds.filter((id) => !sel.excludedIds.includes(id))
}

export function toggleExclusion(sel: ReviewSelection, trackletId: string): ReviewSelection {
  if (!sel.memberIds.includes(trackletId)) return sel
  const excluded = sel.excludedIds.includes(trackletId)
    ? sel.excludedIds.filter((id) => id !== trackletId)
    : [...sel.excludedIds, trackletId]
  return { ...sel, excludedIds: sel.memberIds.filter((id) => excluded.includes(id)) }
}

export function selectAll(sel: ReviewSelection): ReviewSelection {
  return { ...sel, excludedIds: [] }
}

export function selectOnly(sel: ReviewSelection, ids: string[]): ReviewSelection {
  return { ...sel, excludedIds: sel.memberIds.filter((id) => !ids.includes(id)) }
}

export function addHumanLink(sel: ReviewSelection, a: string, b: string): ReviewSelection {
  if (!a || !b || a === b) return sel
  const pair = [a, b].sort() as [string, string]
  if (sel.additionalLinks.some(([x, y]) => x === pair[0] && y === pair[1])) return sel
  return { ...sel, additionalLinks: [...sel.additionalLinks, pair] }
}

export function removeHumanLink(sel: ReviewSelection, a: string, b: string): ReviewSelection {
  const pair = [a, b].sort()
  return { ...sel, additionalLinks: sel.additionalLinks.filter(([x, y]) => !(x === pair[0] && y === pair[1])) }
}

/** The read-only plan request. Exclusions go into the selection only; they never become dispositions or events. */
export function buildPlanRequest(sel: ReviewSelection): GroupReviewRequest {
  return {
    job_id: sel.jobId,
    proposal_run_id: sel.proposalRunId,
    proposal_group_id: sel.proposalGroupId,
    selected_tracklet_ids: selectedIds(sel),
    additional_links: sel.additionalLinks.map(([a, b]) => [a, b] as [string, string]),
    acknowledge_warnings: sel.acknowledgeWarnings,
  }
}

/** Stable key of what was planned: a plan is valid for confirmation only while the selection is unchanged. */
export function selectionKey(sel: ReviewSelection): string {
  return JSON.stringify(buildPlanRequest(sel))
}

// -------------------------------------------------------------------------------------------------------------
// Confirmation gate
// -------------------------------------------------------------------------------------------------------------
export type GateReason =
  | 'REVIEWER_REQUIRED'
  | 'PLAN_REQUIRED'
  | 'PLAN_OUTDATED'
  | 'PLAN_NOT_COMMITTABLE'
  | 'PROPOSAL_STALE'
  | 'SUBMISSION_IN_FLIGHT'
  | 'PENDING_SUBMISSION_UNRESOLVED'

export interface ConfirmGateInput {
  reviewer: string
  plan: GroupReviewPlan | null
  planSelectionKey: string | null
  currentSelectionKey: string
  inFlight: boolean
  hasUnresolvedPending?: boolean
}

export function reviewerIsValid(reviewer: string | null | undefined): boolean {
  const value = String(reviewer ?? '').trim()
  return value.length >= 2 && value.length <= 120
}

/** Every reason the authoritative "Confirm and commit" action is unavailable (empty = allowed). */
export function confirmGate(input: ConfirmGateInput): GateReason[] {
  const reasons: GateReason[] = []
  if (!reviewerIsValid(input.reviewer)) reasons.push('REVIEWER_REQUIRED')
  if (!input.plan) reasons.push('PLAN_REQUIRED')
  else {
    if (input.planSelectionKey !== input.currentSelectionKey) reasons.push('PLAN_OUTDATED')
    if (input.plan.plan_status === 'STALE_PROPOSAL') reasons.push('PROPOSAL_STALE')
    else if (!input.plan.committable || input.plan.plan_status !== 'READY') reasons.push('PLAN_NOT_COMMITTABLE')
  }
  if (input.inFlight) reasons.push('SUBMISSION_IN_FLIGHT')
  if (input.hasUnresolvedPending) reasons.push('PENDING_SUBMISSION_UNRESOLVED')
  return reasons
}

export const GATE_MESSAGES: Record<GateReason, string> = {
  REVIEWER_REQUIRED: 'Enter your reviewer name (it is recorded on every decision).',
  PLAN_REQUIRED: 'Generate a review plan first.',
  PLAN_OUTDATED: 'The selection changed after the plan was generated; generate a new plan.',
  PLAN_NOT_COMMITTABLE: 'The backend plan is not committable.',
  PROPOSAL_STALE: 'The proposal run is stale; regenerate proposals before accepting.',
  SUBMISSION_IN_FLIGHT: 'A submission is already in progress.',
  PENDING_SUBMISSION_UNRESOLVED: 'Resolve the pending submission (retry it exactly) before starting another.',
}

// -------------------------------------------------------------------------------------------------------------
// Plan description (what the confirmation dialog states)
// -------------------------------------------------------------------------------------------------------------
export type PlanValidity = 'VALID' | 'NOTHING_TO_COMMIT' | 'REFUSED' | 'DISCONNECTED' | 'STALE' | 'ACKNOWLEDGEMENT_REQUIRED'
  | 'INVALID_SELECTION'

export interface PlanDescription {
  validity: PlanValidity
  associatedTrackletIds: string[]
  excludedTrackletIds: string[]
  createsNewIdentity: boolean
  affectedIdentity: { canonical_identity_id: string; display_player_number: number | null } | null
  mergesIdentities: boolean
  components: string[][]
  operationCount: number
  unresolvedRelationshipCount: number
  blockingConflictTypes: string[]
  headline: string
}

export function describePlan(plan: GroupReviewPlan): PlanDescription {
  const status = plan.plan_status
  const validity: PlanValidity = status === 'READY' ? 'VALID'
    : status === 'NOTHING_TO_COMMIT' ? 'NOTHING_TO_COMMIT'
      : status === 'DISCONNECTED_SELECTION' ? 'DISCONNECTED'
        : status === 'STALE_PROPOSAL' ? 'STALE'
          : status === 'ACKNOWLEDGEMENT_REQUIRED' ? 'ACKNOWLEDGEMENT_REQUIRED'
            : status === 'INVALID_SELECTION' ? 'INVALID_SELECTION' : 'REFUSED'
  const result = plan.resulting_identity
  const associated = result.simulated_member_tracklet_ids
    ?? plan.selection.selected_tracklets.map((t) => t.tracklet_id)
  const conflictTypes = Array.from(new Set(plan.validation.blocking_conflicts.map((c) => String(c.type))))
  const headline = validity === 'VALID'
    ? `${plan.operations.length} link decision(s) will ${result.allocation === 'NEW_IDENTITY'
      ? 'create a new anonymous PROVISIONAL identity' : result.allocation === 'MERGES_EXISTING'
        ? `merge existing identities into P${result.display_player_number}`
        : `extend P${result.display_player_number}`}.`
    : validity === 'DISCONNECTED' ? `The selected relationships do not connect the selection: ${plan.components.length} separate components. No bridging link is invented.`
      : validity === 'STALE' ? 'The proposal run is stale and cannot be accepted.'
        : validity === 'NOTHING_TO_COMMIT' ? 'Every selected relationship is already satisfied.'
          : validity === 'ACKNOWLEDGEMENT_REQUIRED' ? 'Temporal warnings need explicit acknowledgement (hard conflicts can never be acknowledged).'
            : validity === 'INVALID_SELECTION' ? 'Select at least two tracklets.'
              : `Refused by whole-group validation${conflictTypes.length ? `: ${conflictTypes.join(', ')}` : ''}.`
  return {
    validity,
    associatedTrackletIds: validity === 'VALID' ? associated : [],
    excludedTrackletIds: plan.selection.excluded_tracklets.map((t) => t.tracklet_id),
    createsNewIdentity: validity === 'VALID' && result.allocation === 'NEW_IDENTITY',
    affectedIdentity: result.canonical_identity_id
      ? { canonical_identity_id: result.canonical_identity_id, display_player_number: result.display_player_number }
      : null,
    mergesIdentities: result.allocation === 'MERGES_EXISTING',
    components: plan.components,
    operationCount: plan.operations.length,
    unresolvedRelationshipCount: plan.unresolved_after_commit.relationships.length
      + plan.unresolved_after_commit.competing_relationships.length,
    blockingConflictTypes: conflictTypes,
    headline,
  }
}

// -------------------------------------------------------------------------------------------------------------
// Stable idempotency and pending submissions (survive refresh; retries reuse the exact same body)
// -------------------------------------------------------------------------------------------------------------
export interface PendingSubmission {
  matchId: string
  /** Exact body sent (includes the idempotency key and expected revision): an exact retry resends it unchanged. */
  request: GroupReviewCommitRequest
  planId: string
  proposalLabel: string | null
  createdAt: string
  lastStatus: string | null
  batchId: string | null
}

type KV = Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>
const PENDING_KEY = 'sportsalgo-pending-group-reviews'

export function newIdempotencyKeyFor(prefix: string, random: () => string): string {
  return `${prefix}-${random()}`
}

/** Build the authoritative request ONCE at confirmation time (one key per confirmed plan). */
export function createPendingSubmission(args: {
  selection: ReviewSelection
  plan: GroupReviewPlan
  reviewer: string
  notes?: string
  key: string
  nowIso: string
}): PendingSubmission {
  const { selection, plan } = args
  return {
    matchId: selection.matchId,
    request: {
      ...buildPlanRequest(selection),
      reviewer: args.reviewer.trim(),
      idempotency_key: args.key,
      expected_canonical_revision: plan.canonical_revision,
      expected_proposal_content_sha256: plan.source.proposal_content_sha256,
      ...(args.notes?.trim() ? { notes: args.notes.trim() } : {}),
    },
    planId: plan.plan_id,
    proposalLabel: plan.source.proposal_label ?? null,
    createdAt: args.nowIso,
    lastStatus: null,
    batchId: null,
  }
}

export function loadPending(storage: KV | null, matchId: string): PendingSubmission[] {
  if (!storage) return []
  try {
    const all = JSON.parse(storage.getItem(PENDING_KEY) || '[]')
    return Array.isArray(all) ? all.filter((p) => p && p.matchId === matchId && p.request?.idempotency_key) : []
  } catch {
    return []
  }
}

export function savePending(storage: KV | null, pending: PendingSubmission): void {
  if (!storage) return
  let all: PendingSubmission[] = []
  try {
    all = JSON.parse(storage.getItem(PENDING_KEY) || '[]')
    if (!Array.isArray(all)) all = []
  } catch {
    all = []
  }
  const rest = all.filter((p) => p.request?.idempotency_key !== pending.request.idempotency_key)
  storage.setItem(PENDING_KEY, JSON.stringify([...rest, pending]))
}

export function removePending(storage: KV | null, idempotencyKey: string): void {
  if (!storage) return
  try {
    const all = JSON.parse(storage.getItem(PENDING_KEY) || '[]')
    storage.setItem(PENDING_KEY, JSON.stringify((Array.isArray(all) ? all : [])
      .filter((p: PendingSubmission) => p.request?.idempotency_key !== idempotencyKey)))
  } catch {
    storage.removeItem(PENDING_KEY)
  }
}

// -------------------------------------------------------------------------------------------------------------
// Outcome interpretation
// -------------------------------------------------------------------------------------------------------------
export type NextAction =
  | 'NONE'
  | 'RETRY_SAME_REQUEST'
  | 'REBUILD_PLAN'
  | 'REGENERATE_PROPOSALS'
  | 'RECOVER_PROJECTIONS'
  | 'ADJUST_SELECTION'

export interface OutcomeView {
  tone: 'success' | 'warning' | 'error' | 'info'
  title: string
  message: string
  committedCount: number
  pendingCount: number
  nextAction: NextAction
  /** Keep the pending submission (exact retry later) or drop it. */
  keepPending: boolean
  /** Reload identities / queue / revision after this outcome. */
  refreshAuthoritativeState: boolean
  /** The previous plan must not be confirmed again. */
  invalidatePlan: boolean
}

export function interpretBatch(result: Pick<GroupReviewBatchResult, 'batch_status' | 'committed_event_ids' | 'code'
  | 'pending_operation_count' | 'message' | 'refused_operation' | 'projection_status'>): OutcomeView {
  const committed = result.committed_event_ids?.length ?? 0
  const pending = result.pending_operation_count ?? 0
  switch (result.batch_status) {
    case 'COMMITTED':
      return { tone: 'success', title: 'Committed', message: `${committed} human decision(s) recorded through the event-first transaction service.`,
        committedCount: committed, pendingCount: 0, nextAction: 'NONE', keepPending: false, refreshAuthoritativeState: true, invalidatePlan: true }
    case 'ALREADY_COMMITTED':
      return { tone: 'success', title: 'Already committed', message: 'This exact submission was already recorded; no duplicate decisions were created.',
        committedCount: committed, pendingCount: 0, nextAction: 'NONE', keepPending: false, refreshAuthoritativeState: true, invalidatePlan: true }
    case 'NOTHING_TO_COMMIT':
      return { tone: 'info', title: 'Nothing to commit', message: 'Every selected relationship is already part of one canonical identity.',
        committedCount: 0, pendingCount: 0, nextAction: 'NONE', keepPending: false, refreshAuthoritativeState: true, invalidatePlan: true }
    case 'RECOVERY_REQUIRED':
      return { tone: 'warning', title: 'Committed · projections need recovery', message: 'All decisions are committed, but a derived projection could not be refreshed. Retry the same submission or run projection recovery.',
        committedCount: committed, pendingCount: 0, nextAction: 'RECOVER_PROJECTIONS', keepPending: true, refreshAuthoritativeState: true, invalidatePlan: true }
    case 'PARTIALLY_COMMITTED':
    case 'IN_PROGRESS':
    case 'INTERRUPTED_BEFORE_FIRST_COMMIT':
    case 'COMMITTED_PROJECTIONS_PENDING':
      return { tone: 'warning', title: 'Partially committed', message: `${committed} decision(s) are committed and ${pending} remain pending. The batch is resumable, not atomic: retry the exact same submission to continue. Completed decisions are never resubmitted as new decisions.`,
        committedCount: committed, pendingCount: pending, nextAction: 'RETRY_SAME_REQUEST', keepPending: true, refreshAuthoritativeState: true, invalidatePlan: true }
    case 'STALE_REVIEW_PLAN':
      return { tone: 'warning', title: 'Review plan is stale', message: result.code === 'STALE_PROPOSAL'
        ? 'The proposal run changed or became stale. Regenerate proposals, then review again.'
        : `Identity state changed since the plan was generated${committed ? ` (${committed} decision(s) from this batch were committed before the change)` : ''}. Generate a fresh plan and confirm again.`,
        committedCount: committed, pendingCount: pending, nextAction: result.code === 'STALE_PROPOSAL' ? 'REGENERATE_PROPOSALS' : 'REBUILD_PLAN',
        keepPending: false, refreshAuthoritativeState: true, invalidatePlan: true }
    case 'REFUSED':
    default:
      return { tone: 'error', title: 'Refused · nothing committed', message: result.message || `The backend refused the plan (${result.code || result.batch_status}).`,
        committedCount: committed, pendingCount: pending, nextAction: 'ADJUST_SELECTION', keepPending: false, refreshAuthoritativeState: false, invalidatePlan: true }
  }
}

// -------------------------------------------------------------------------------------------------------------
// Action semantics (what each review button does); used by the UI and asserted in tests
// -------------------------------------------------------------------------------------------------------------
export const REVIEW_ACTION_SEMANTICS = {
  ACCEPT: { authoritative: true, route: 'POST /identity/review/batches', createsCannotLink: false },
  EXCLUDE: { authoritative: false, route: 'selection only (plan request)', createsCannotLink: false },
  SAVE_EXCLUSION: { authoritative: false, route: 'POST /identity/review/dispositions EXCLUDE_MEMBER', createsCannotLink: false },
  REJECT_PROPOSAL: { authoritative: false, route: 'POST /identity/review/dispositions REJECT_PROPOSAL', createsCannotLink: false },
  REJECT_RELATIONSHIP: { authoritative: false, route: 'POST /identity/review/dispositions REJECT_RELATIONSHIP', createsCannotLink: false },
  DEFER: { authoritative: false, route: 'POST /identity/review/dispositions DEFER_PROPOSAL / DEFER_RELATIONSHIP', createsCannotLink: false },
  DIFFERENT_PERSON: { authoritative: true, route: 'POST /identity/review/different-person', createsCannotLink: true },
} as const

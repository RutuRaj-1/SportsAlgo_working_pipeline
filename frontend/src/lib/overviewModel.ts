// Phase 9A: presentation model of GET /overview. Every number comes from a backend field with its own denominator;
// machine proposal coverage, human-reviewed coverage and recognition accuracy are kept in separate groups.
import type { MatchOverview } from '../types'

export interface Metric {
  id: string
  label: string
  value: number | string | null
  /** "of N" denominator shown next to the value, when the backend provides it. */
  denominator?: number | null
  note?: string
}

export interface MetricGroup {
  id: 'tracking' | 'machine' | 'canonical' | 'review' | 'evaluation'
  title: string
  subtitle: string
  metrics: Metric[]
}

const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null)

export function overviewMetricGroups(ov: MatchOverview): MetricGroup[] {
  const t = ov.tracklets
  const m = ov.machine_proposals
  const c = ov.canonical
  const r = ov.review
  const total = num(t?.total)
  return [
    {
      id: 'tracking', title: 'Tracking (Stage 9)', subtitle: 'Tracklets are tracker fragments, not players.',
      metrics: [
        { id: 'tracklets_total', label: 'Tracklets', value: total },
        { id: 'evidence_eligible', label: 'Evidence-eligible', value: num(t?.evidence_eligible), denominator: total },
        { id: 'evidence_ineligible', label: 'Evidence-ineligible', value: num(t?.evidence_ineligible), denominator: total,
          note: 'No eligible appearance crops; these cannot be grouped automatically.' },
      ],
    },
    {
      id: 'machine', title: 'Machine proposals (not authoritative)',
      subtitle: 'Shadow-mode suggestions. A group count is not a player count.',
      metrics: [
        { id: 'proposal_groups', label: 'Proposal groups', value: num(m?.proposal_group_count) },
        { id: 'review_required', label: 'Review required', value: num(m?.review_required_group_count),
          denominator: num(m?.proposal_group_count) },
        { id: 'machine_associated', label: 'Tracklets in proposals', value: num(m?.machine_associated_tracklets), denominator: total },
        { id: 'machine_unresolved', label: 'Unresolved by grouping', value: num(m?.machine_unresolved_tracklets), denominator: total },
      ],
    },
    {
      id: 'canonical', title: 'Human-reviewed identities',
      subtitle: 'Only explicit human decisions create canonical identities.',
      metrics: [
        { id: 'canonical_identities', label: 'Canonical identities', value: num(c?.human_authorised_identity_count) },
        { id: 'verified_roster', label: 'Roster-verified', value: num(c?.verified_roster_identity_count),
          denominator: num(c?.human_authorised_identity_count) },
        { id: 'canonical_associated', label: 'Tracklets in identities', value: num(t?.canonically_associated), denominator: total },
        { id: 'canonical_unresolved', label: 'Tracklets unresolved', value: num(t?.canonically_unresolved), denominator: total },
        { id: 'ambiguous', label: 'Conflicted (AMBIGUOUS)', value: c ? c.ambiguous_identities.length : null },
        { id: 'cannot_links', label: 'Cannot-link decisions', value: num(c?.active_cannot_links) },
      ],
    },
    {
      id: 'review', title: 'Review progress', subtitle: 'Review state of the selected proposal run.',
      metrics: [
        { id: 'pending_reviews', label: 'Pending group reviews', value: num(r?.pending_group_reviews),
          denominator: num(m?.proposal_group_count) },
        { id: 'batches_attention', label: 'Batches needing attention', value: r ? r.batches.needing_attention.length : null },
      ],
    },
    {
      id: 'evaluation', title: 'Recognition accuracy', subtitle: 'Independent frozen ground truth only.',
      metrics: [
        { id: 'accuracy', label: 'Re-ID accuracy', value: accuracyDisplay(ov) },
        { id: 'gt_datasets', label: 'Ground-truth datasets', value: num(ov.evaluation?.ground_truth_datasets) },
      ],
    },
  ]
}

/** Accuracy is NOT_MEASURED unless the backend reports a measured value; proposal coverage is never accuracy. */
export function accuracyDisplay(ov: Pick<MatchOverview, 'evaluation'> | null | undefined): string {
  const value = ov?.evaluation?.real_match_reid_accuracy
  return typeof value === 'string' && value && value !== 'NOT_MEASURED' ? value : 'NOT_MEASURED'
}

export type IdentitySetupState =
  | 'NO_VIDEO'
  | 'NO_CV_JOB'
  | 'NO_PROPOSALS'
  | 'PROPOSALS_STALE'
  | 'PROJECTION_RECOVERY_REQUIRED'
  | 'READY'

export interface SetupAction {
  state: IdentitySetupState
  message: string
  actionLabel: string | null
  /** Route segment under /matches/:matchId (frontend), never a backend path. */
  actionTo: string | null
}

/** What is missing before identity review is meaningful, and the action that produces it. */
export function identitySetupState(ov: MatchOverview): SetupAction {
  if (!ov.source_video?.available && !ov.selected_job_id) {
    return { state: 'NO_VIDEO', message: 'No source video has been uploaded for this match.', actionLabel: 'Upload video', actionTo: 'processing' }
  }
  if (!ov.selected_job_id) {
    return { state: 'NO_CV_JOB', message: 'No completed CV job with Stage 9 tracklets exists yet.', actionLabel: 'Start processing', actionTo: 'processing' }
  }
  if (ov.projection_consistency?.status && ov.projection_consistency.status !== 'CONSISTENT'
      && ov.projection_consistency.status !== 'UNAVAILABLE') {
    return { state: 'PROJECTION_RECOVERY_REQUIRED', message: 'A derived identity projection lags the authoritative history.', actionLabel: 'Open identities (recovery)', actionTo: 'identities' }
  }
  const mp = ov.machine_proposals
  if (!mp || !mp.selected_proposal_run_id) {
    return { state: 'NO_PROPOSALS', message: 'This CV job has no current proposal run (evidence, reconciliation or grouping is missing or stale).', actionLabel: 'Run identity workflow', actionTo: 'processing' }
  }
  if (mp.selected_run_freshness && mp.selected_run_freshness !== 'CURRENT') {
    return { state: 'PROPOSALS_STALE', message: 'The selected proposal run is stale.', actionLabel: 'Re-run identity workflow', actionTo: 'processing' }
  }
  return { state: 'READY', message: 'Proposals are current and ready for optional human review.', actionLabel: 'Open Human Review', actionTo: 'review' }
}

export type ListState = 'UNINITIALISED' | 'EMPTY' | 'FILTERED_EMPTY' | 'ROWS'

/** Distinguish "no identity system yet" from "no identities" from "filter hides everything". */
export function listState(args: { initialised: boolean; total: number; filterActive: boolean }): ListState {
  if (!args.initialised) return 'UNINITIALISED'
  if (args.total > 0) return 'ROWS'
  return args.filterActive ? 'FILTERED_EMPTY' : 'EMPTY'
}

export const LIST_STATE_MESSAGES: Record<Exclude<ListState, 'ROWS'>, string> = {
  UNINITIALISED: 'The identity system has not been initialised for this match: no CV job with tracklets or no identity history yet.',
  EMPTY: 'No canonical identities yet. Identities appear only after an explicit human review decision.',
  FILTERED_EMPTY: 'No identities match the current filter.',
}

export type RosterState = 'EMPTY_ROSTER' | 'NOT_INITIALISED' | 'CONFIGURED'

/** An empty roster is a valid configuration: anonymous canonical identities work without one. */
export function rosterState(roster: { initialized?: boolean; players?: unknown[] } | null | undefined): RosterState {
  if (!roster) return 'EMPTY_ROSTER'
  const players = Array.isArray(roster.players) ? roster.players.length : 0
  if (players > 0) return 'CONFIGURED'
  return roster.initialized === false ? 'NOT_INITIALISED' : 'EMPTY_ROSTER'
}

/** Recognition cues and whether the backend actually consumes them (no implied OCR / team / camera support). */
export const RECOGNITION_CUE_SUPPORT: Array<{ cue: string; status: 'USED' | 'EXPERIMENTAL' | 'NOT_IMPLEMENTED'; note: string }> = [
  { cue: 'Appearance (Swin6 Re-ID)', status: 'USED', note: 'Unmasked fallback: part visibility unavailable (ALL_ZERO_UNAVAILABLE).' },
  { cue: 'Temporal / spatial / motion / boundary / scale', status: 'EXPERIMENTAL', note: 'Multi-cue profiles only; uncalibrated weights.' },
  { cue: 'Jersey number OCR', status: 'NOT_IMPLEMENTED', note: 'Roster jersey numbers are stored but not recognised in video.' },
  { cue: 'Team / kit recognition', status: 'NOT_IMPLEMENTED', note: 'Team metadata is stored but not used for grouping.' },
  { cue: 'Camera calibration / pitch coordinates', status: 'NOT_IMPLEMENTED', note: 'No homography; metrics are image-space.' },
  { cue: 'Cross-match identity', status: 'NOT_IMPLEMENTED', note: 'Canonical identities are match-scoped.' },
  { cue: 'Roster reference photos', status: 'EXPERIMENTAL', note: 'Indexed for legacy candidate ranking; never auto-confirms.' },
]

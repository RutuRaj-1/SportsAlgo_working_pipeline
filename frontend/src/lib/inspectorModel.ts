// Phase 9B: tracklet identity inspector presentation (pure). Findings are backend reason codes; the text below only
// explains what a recorded code means. An unknown code is shown verbatim — nothing is inferred beyond it.
import type { InspectorFinding, TrackletInspection } from '../types'

export interface FindingView {
  code: string
  title: string
  explanation: string
  source: string
  tone: 'emerald' | 'amber' | 'rose' | 'sky' | 'slate'
  detail: unknown
}

const BASE: Record<string, Omit<FindingView, 'code' | 'source' | 'detail'>> = {
  MEMBER_OF_CANONICAL_IDENTITY: { title: 'Belongs to a canonical identity', explanation: 'A human review event linked this tracklet to a canonical identity.', tone: 'emerald' },
  CANONICALLY_UNRESOLVED: { title: 'Canonically unresolved', explanation: 'No human decision links this tracklet to any canonical identity.', tone: 'slate' },
  NO_ELIGIBLE_APPEARANCE_EVIDENCE: { title: 'No eligible appearance evidence', explanation: 'The verified evidence manifest has no READY crops for this tracklet, so it cannot be compared by appearance.', tone: 'amber' },
  EVIDENCE_STALE: { title: 'Evidence is stale', explanation: 'The evidence manifest no longer matches its sources; crops are withheld.', tone: 'amber' },
  GENUINE_FLAG_UNAVAILABLE: { title: 'Genuine flag unavailable', explanation: 'Stage 9 has no synthetic flag; genuine and interpolated rows cannot be separated.', tone: 'amber' },
  REJECTED_BY_REVIEWER: { title: 'Rejected by a reviewer', explanation: 'A non-revoked reject event names this tracklet.', tone: 'rose' },
  CANNOT_LINK: { title: 'Blocked by a cannot-link', explanation: 'An explicit DIFFERENT_PERSON constraint forbids linking it with the listed tracklets.', tone: 'rose' },
  NOT_IN_PROPOSAL_RUN: { title: 'Not covered by the proposal run', explanation: 'The selected run neither grouped it nor listed it as unresolved.', tone: 'slate' },
  PROPOSAL_RUN_STALE: { title: 'Proposal run is stale', explanation: 'The run no longer matches its inputs; its groups cannot be accepted.', tone: 'amber' },
  NO_PROPOSAL_RUN: { title: 'No proposal run', explanation: 'No machine proposal run is available for this job.', tone: 'slate' },
  OPEN_REVIEW_ISSUE: { title: 'Open review issue', explanation: 'The proposal run flagged an issue on this member.', tone: 'amber' },
  CANONICAL_REVIEW_ISSUE: { title: 'Canonical review issue', explanation: 'The canonical projection records an issue on this tracklet.', tone: 'amber' },
  IDENTITY_AMBIGUOUS: { title: 'Identity is ambiguous', explanation: 'The identity has an open conflict and is never auto-resolved.', tone: 'rose' },
}

const MACHINE_REASON: Record<string, string> = {
  INELIGIBLE_EVIDENCE: 'Excluded from grouping because it has no eligible appearance evidence.',
  ABSTAINED_AMBIGUOUS: 'The run abstained: candidate relationships were ambiguous (low margin or not selected).',
  NO_ACCEPTED_RELATIONSHIP: 'No relationship passed the run’s acceptance rules.',
}

export function findingView(f: InspectorFinding): FindingView {
  const [head, tail] = f.code.split(':', 2)
  if (head === 'MACHINE_UNRESOLVED') {
    return {
      code: f.code, source: f.source, detail: f.detail, tone: 'amber',
      title: `Machine unresolved: ${tail}`,
      explanation: MACHINE_REASON[tail] ?? 'Reason code recorded by the proposal run (no further attribution).',
    }
  }
  if (head === 'DISPOSITION') {
    return {
      code: f.code, source: f.source, detail: f.detail, tone: 'sky',
      title: `Review-session disposition: ${tail}`,
      explanation: 'Non-authoritative review-session state. It never changes identity membership.',
    }
  }
  const base = BASE[f.code]
  return base
    ? { code: f.code, source: f.source, detail: f.detail, ...base }
    : { code: f.code, source: f.source, detail: f.detail, tone: 'slate', title: f.code, explanation: 'Recorded by the backend; no further explanation is available.' }
}

/** Headline status of an inspected tracklet, in precedence order (conflicts first). */
export function inspectionHeadline(r: Pick<TrackletInspection, 'findings'>): string {
  const codes = r.findings.map((f) => f.code)
  if (codes.includes('IDENTITY_AMBIGUOUS')) return 'Ambiguous canonical identity'
  if (codes.includes('MEMBER_OF_CANONICAL_IDENTITY')) return 'Belongs to a canonical identity'
  if (codes.includes('CANNOT_LINK')) return 'Unresolved — blocked by a cannot-link'
  if (codes.includes('REJECTED_BY_REVIEWER')) return 'Unresolved — rejected by a reviewer'
  if (codes.includes('NO_ELIGIBLE_APPEARANCE_EVIDENCE')) return 'Unresolved — no eligible appearance evidence'
  const machine = codes.find((c) => c.startsWith('MACHINE_UNRESOLVED:'))
  if (machine) return `Unresolved — ${machine.split(':')[1]}`
  if (codes.includes('CANONICALLY_UNRESOLVED')) return 'Unresolved'
  return 'No recorded explanation'
}

/** Link target for "review this" from the inspector: the group in Human Review when the tracklet is in one. */
export function reviewLink(matchId: string, r: Pick<TrackletInspection, 'job_id' | 'proposal'>): string | null {
  const g = r.proposal.groups[0]
  if (!g || !r.proposal.proposal_run_id) return null
  const p = new URLSearchParams({ tab: 'group', job: r.job_id, run: r.proposal.proposal_run_id, group: g.proposal_group_id })
  return `/matches/${matchId}/review?${p.toString()}`
}

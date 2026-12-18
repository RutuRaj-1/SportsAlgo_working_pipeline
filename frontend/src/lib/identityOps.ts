// Phase 9A: controlled canonical-identity operations through the existing Phase 6 event route. Each prepared
// operation gets ONE idempotency key and ONE expected revision; preview (dry-run validation) and the confirmed
// submission send the identical payload, and a network retry resends it unchanged.
import type { IdentityEventSubmitPayload } from '../types'

export type IdentityOpKind = 'ASSIGN_ROSTER' | 'MERGE' | 'SPLIT' | 'REVOKE'

export interface PreparedIdentityOp {
  kind: IdentityOpKind
  payload: IdentityEventSubmitPayload
  summary: string
  destructive: boolean
}

interface Base {
  jobId: string
  reviewer: string
  expectedRevision: string
  key: string
  notes?: string
}

function base(args: Base) {
  return {
    job_id: args.jobId,
    reviewer: args.reviewer.trim(),
    idempotency_key: args.key,
    expected_canonical_revision: args.expectedRevision,
    ...(args.notes?.trim() ? { notes: args.notes.trim() } : {}),
  }
}

export function prepareAssignRoster(args: Base & { canonicalIdentityId: string; displayNumber: number; rosterPlayerId: string; playerName: string }): PreparedIdentityOp {
  return {
    kind: 'ASSIGN_ROSTER',
    payload: { ...base(args), event_type: 'assign_identity_to_roster', canonical_identity_id: args.canonicalIdentityId, roster_player_id: args.rosterPlayerId },
    summary: `Bind P${args.displayNumber} to roster player ${args.playerName}. P${args.displayNumber} becomes VERIFIED; its ID and number do not change.`,
    destructive: false,
  }
}

export function prepareMerge(args: Base & { canonicalIdentityId: string; otherCanonicalIdentityId: string; numbers: [number, number] }): PreparedIdentityOp {
  const [a, b] = args.numbers
  const survivor = Math.min(a, b)
  return {
    kind: 'MERGE',
    payload: { ...base(args), event_type: 'merge_identities', canonical_identity_id: args.canonicalIdentityId, other_canonical_identity_id: args.otherCanonicalIdentityId },
    summary: `Merge P${a} and P${b}. The earliest-allocated identity (P${survivor}) survives; the other becomes an alias that resolves to it.`,
    destructive: true,
  }
}

export function prepareSplit(args: Base & { canonicalIdentityId: string; displayNumber: number; departingTrackletIds: string[] }): PreparedIdentityOp {
  return {
    kind: 'SPLIT',
    payload: { ...base(args), event_type: 'split_identity', canonical_identity_id: args.canonicalIdentityId,
      departing_members: args.departingTrackletIds.map((t) => ({ tracklet_id: t })) },
    summary: `Split ${args.departingTrackletIds.length} tracklet(s) out of P${args.displayNumber}. P${args.displayNumber} keeps its ID and number; the departing tracklets get a new identity.`,
    destructive: true,
  }
}

export function prepareRevoke(args: Base & { eventId: string; eventType: string; subjectTrackletId: string }): PreparedIdentityOp {
  return {
    kind: 'REVOKE',
    payload: { ...base(args), event_type: 'revoke', revokes_event_id: args.eventId, subject: { tracklet_id: args.subjectTrackletId } },
    summary: `Revoke ${args.eventType} event ${args.eventId}. The original decision stays in the append-only history; only its effect is withdrawn.`,
    destructive: true,
  }
}

/** Whether a prepared op still matches what the operator sees (a changed revision requires a new preview). */
export function preparedIsCurrent(op: PreparedIdentityOp | null, currentRevision: string | null | undefined): boolean {
  return Boolean(op && currentRevision && op.payload.expected_canonical_revision === currentRevision)
}

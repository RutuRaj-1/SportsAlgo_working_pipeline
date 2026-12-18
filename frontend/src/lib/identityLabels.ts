// Phase 9A: one place that decides how every identifier level is shown. Tracklets, machine proposal groups,
// canonical identities and roster players are different things and must never look interchangeable.
import type { CanonicalIdentityStateValue } from '../types'

export type IdentifierKind = 'TRACKLET' | 'PROPOSAL_GROUP' | 'PROPOSAL_RUN' | 'CANONICAL_IDENTITY' | 'ROSTER_PLAYER' | 'UNKNOWN'

/** Classify a raw identifier string by its backend prefix (never by position or count). */
export function classifyIdentifier(id: string | null | undefined): IdentifierKind {
  const value = String(id ?? '').trim()
  if (/^trk_\d+$/.test(value)) return 'TRACKLET'
  if (/^pg_[0-9a-f]+$/.test(value) || /^G\d{3,}$/.test(value)) return 'PROPOSAL_GROUP'
  if (/^gpr_[0-9a-f]+$/.test(value)) return 'PROPOSAL_RUN'
  if (/^cid_[0-9a-f]+$/.test(value)) return 'CANONICAL_IDENTITY'
  if (/^plr_/.test(value)) return 'ROSTER_PLAYER'
  return 'UNKNOWN'
}

/** `trk_0015` / `15` -> `trk_0015` (the backend tracklet ID format). */
export function trackletId(value: string | number): string {
  const text = String(value).trim()
  if (/^\d+$/.test(text)) return `trk_${text.padStart(4, '0')}`
  return text
}

/** Local tracker number (`trk_0015` -> 15). Only ever a job-scoped tracking number, never a player number. */
export function trackNumber(value: string | number): number | null {
  const match = /(\d+)$/.exec(String(value))
  return match ? Number(match[1]) : null
}

/** Tracklet label: always "Track N", never "Player". */
export function trackletLabel(value: string | number): string {
  const n = trackNumber(value)
  return n === null ? String(value) : `Track ${n}`
}

/** Machine proposal label: run-scoped G-label, explicitly a machine suggestion. */
export function proposalLabel(label: string, runId?: string | null): string {
  return runId ? `${label} · machine proposal (${shortId(runId)})` : `${label} · machine proposal`
}

export function shortId(id: string | null | undefined, keep = 8): string {
  if (!id) return '—'
  const [prefix, rest] = id.includes('_') ? [id.slice(0, id.indexOf('_') + 1), id.slice(id.indexOf('_') + 1)] : ['', id]
  return rest.length > keep ? `${prefix}${rest.slice(0, keep)}…` : id
}

export const CANONICAL_STATE_INFO: Record<
  CanonicalIdentityStateValue | 'RETIRED' | 'SUPERSEDED',
  { label: string; description: string; tone: 'emerald' | 'sky' | 'amber' | 'slate' | 'rose' }
> = {
  PROVISIONAL: {
    label: 'Human-linked · not roster-verified',
    description: 'Tracklets linked by an explicit human decision. Anonymous until bound to a roster player.',
    tone: 'sky',
  },
  VERIFIED: {
    label: 'Roster-verified',
    description: 'Bound to a roster player by an explicit human decision.',
    tone: 'emerald',
  },
  AMBIGUOUS: {
    label: 'Conflict · unresolved',
    description: 'Human decisions contradict each other (cannot-link, roster or co-presence). Never auto-resolved.',
    tone: 'amber',
  },
  UNKNOWN: { label: 'Unresolved', description: 'No human-linked identity.', tone: 'slate' },
  RETIRED: { label: 'Retired', description: 'All supporting decisions were revoked; the number is never reused.', tone: 'slate' },
  SUPERSEDED: { label: 'Merged into another identity', description: 'Absorbed by a merge; resolves to its survivor.', tone: 'slate' },
}

/** Persistent player label from the backend display number only (never array index, tracklet or group ID). */
export function canonicalLabel(displayPlayerNumber: number | null | undefined): string {
  return typeof displayPlayerNumber === 'number' && Number.isInteger(displayPlayerNumber) && displayPlayerNumber > 0
    ? `P${displayPlayerNumber}`
    : 'Unresolved'
}

export function canonicalStateLabel(state: string | null | undefined): string {
  const key = (state || 'UNKNOWN').toUpperCase() as keyof typeof CANONICAL_STATE_INFO
  return CANONICAL_STATE_INFO[key]?.label ?? String(state)
}

/** True only for a roster-verified identity; a PROVISIONAL identity is never presented as verified. */
export function isRosterVerified(identity: { state?: string | null; roster_player_id?: string | null }): boolean {
  return identity.state === 'VERIFIED' && Boolean(identity.roster_player_id)
}

export const MACHINE_STATUS_INFO: Record<string, { label: string; tone: 'indigo' | 'amber' | 'slate' }> = {
  PROPOSED: { label: 'Machine proposal', tone: 'indigo' },
  REVIEW_REQUIRED: { label: 'Machine proposal · review required', tone: 'amber' },
  STALE: { label: 'Stale proposal (regenerate before accepting)', tone: 'slate' },
}

/** Similarity is an uncalibrated score: never a percentage or probability. */
export function formatScore(value: number | null | undefined): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return 'unavailable'
  return `${value.toFixed(3)} (uncalibrated)`
}

/** Media time in m:ss.s from backend seconds (verified clock); never computed from frame / fps here. */
export function formatMediaSeconds(seconds: number | null | undefined): string {
  if (typeof seconds !== 'number' || !Number.isFinite(seconds)) return '—'
  const sign = seconds < 0 ? '-' : ''
  const abs = Math.abs(seconds)
  const m = Math.floor(abs / 60)
  const s = abs - m * 60
  return `${sign}${m}:${s.toFixed(1).padStart(4, '0')}`
}

export function formatGapSeconds(seconds: number | null | undefined): string {
  if (typeof seconds !== 'number' || !Number.isFinite(seconds)) return '—'
  return `${seconds.toFixed(seconds >= 10 ? 1 : 2)} s`
}

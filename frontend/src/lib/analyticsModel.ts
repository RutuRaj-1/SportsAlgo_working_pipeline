// Phase 9B: presentation model for match analytics (pure). Values come from GET /matches/{m}/analytics only.
// Every ratio shows its numerator and denominator; an empty denominator is "Undefined", never 0 % or 100 %.
// Potential (machine) consolidation is always labelled hypothetical and kept apart from reviewed consolidation.
import type { CountMetric, GapSeries, MatchAnalytics } from '../types'

export function metricValueText(m: CountMetric | undefined | null): string {
  if (!m) return 'Unavailable'
  if (m.status === 'UNDEFINED_EMPTY_DENOMINATOR') return 'Undefined (empty denominator)'
  if (m.value === null || m.value === undefined) return m.status === 'UNAVAILABLE' ? 'Unavailable' : 'Not available'
  return typeof m.value === 'number' && m.denominator != null ? `${m.value}%` : String(m.value)
}

/** "10.78% (22 / 204)" for a ratio; the plain value otherwise. */
export function ratioText(m: CountMetric | undefined | null): string {
  if (!m) return 'Unavailable'
  if (m.denominator === undefined) return metricValueText(m)
  const base = metricValueText(m)
  return m.numerator != null && m.denominator != null ? `${base} (${m.numerator} / ${m.denominator})` : base
}

export const RESOLUTION_LABELS: Record<string, string> = {
  MACHINE_GROUPED_AND_CANONICAL: 'In a machine group and human-confirmed',
  MACHINE_GROUPED_ONLY: 'In a machine group only (unreviewed)',
  CANONICAL_ONLY: 'Human-confirmed, not in a machine group',
  NEITHER: 'Unresolved (no group, no identity)',
}

export const UNRESOLVED_REASON_LABELS: Record<string, string> = {
  INELIGIBLE_EVIDENCE: 'No eligible appearance evidence',
  ABSTAINED_AMBIGUOUS: 'Ambiguous candidates (abstained)',
  NO_ACCEPTED_RELATIONSHIP: 'No accepted relationship',
  NO_CANDIDATES: 'No candidates',
  CANNOT_LINK_CONSTRAINT: 'Blocked by a cannot-link',
}

export const REVIEW_STATE_LABELS: Record<string, string> = {
  UNREVIEWED: 'Unreviewed',
  PARTIALLY_REVIEWED: 'Partially reviewed',
  ACCEPTED: 'Accepted',
  REJECTED: 'Rejected',
  DEFERRED: 'Deferred',
}

export function labelFor(key: string, labels: Record<string, string>): string {
  return labels[key] ? `${labels[key]} (${key})` : key
}

export interface BarRow {
  key: string
  label: string
  count: number
  fraction: number // of the largest bar (for width)
  share: number | null // of the total (percentage), null when the total is 0
}

/** Bars for a distribution; widths are relative to the largest bar, shares to the given total. */
export function barRows(rows: Array<{ key: string; count: number }>, labels: Record<string, string> = {}, total?: number | null): BarRow[] {
  const max = Math.max(0, ...rows.map((r) => r.count))
  const sum = total ?? rows.reduce((a, r) => a + r.count, 0)
  return rows.map((r) => ({
    key: r.key,
    label: labels[r.key] ? labels[r.key] : r.key,
    count: r.count,
    fraction: max > 0 ? r.count / max : 0,
    share: sum ? Math.round((1000 * r.count) / sum) / 10 : null,
  }))
}

export interface GapTableRow {
  bucketId: string
  label: string
  boundary: string
  candidate: number
  selected: number
  human: number
  focus: boolean
}

/** Bucket x series table. The 15-20 s, 20-30 s and >30 s strata are flagged for focused inspection. */
export function gapTable(a: MatchAnalytics): GapTableRow[] {
  const g = a.distributions.reappearance_gaps
  const s = g.series
  return g.buckets.map((b) => ({
    bucketId: b.bucket_id,
    label: b.label.replace(' (Primary Target)', ''),
    boundary: b.boundary,
    candidate: s.candidate_relationships.counts[b.bucket_id] ?? 0,
    selected: s.machine_selected_links.counts[b.bucket_id] ?? 0,
    human: s.human_reviewed_identity_gaps.counts[b.bucket_id] ?? 0,
    focus: b.low_seconds >= 15,
  }))
}

export function seriesTotal(s: GapSeries): string {
  return `${s.count}${s.excluded_non_positive_or_missing ? ` (+${s.excluded_non_positive_or_missing} excluded: non-positive or missing gap)` : ''}`
}

export interface ConsolidationRow {
  label: string
  value: string
  kind: 'source' | 'machine' | 'hypothetical' | 'reviewed' | 'unknown'
  note?: string
}

export function consolidationRows(a: MatchAnalytics): ConsolidationRow[] {
  const c = a.consolidation
  const p = c.potential_machine_consolidation
  const show = (v: number | null | undefined) => (v === null || v === undefined ? 'Not available' : String(v))
  return [
    { label: 'Original Stage 9 tracking IDs', value: String(c.original_stage9_tracking_ids), kind: 'source' },
    { label: 'Tracklets in machine proposal groups', value: show(c.tracklets_in_machine_groups), kind: 'machine' },
    { label: 'Machine proposal groups', value: show(c.machine_proposal_groups), kind: 'machine', note: 'Not a player count.' },
    {
      label: 'Potential machine consolidation (hypothetical)',
      value: p.value === null ? (p.status === 'NOT_COMPUTED_OVERLAPPING_GROUPS' ? 'Not computed (groups overlap)' : 'Not available') : String(p.value),
      kind: 'hypothetical',
      note: `${p.formula}. ${p.note}${p.status === 'HYPOTHETICAL_STALE_RUN' ? ' The proposal run is STALE.' : ''}`,
    },
    {
      label: 'Reviewed consolidation (human-confirmed)',
      value: String(c.reviewed_consolidation.value),
      kind: 'reviewed',
      note: `${c.reviewed_consolidation.formula}. Scope: ${c.reviewed_consolidation.scope}.${c.reviewed_consolidation.excluded_ambiguous_identities ? ` ${c.reviewed_consolidation.excluded_ambiguous_identities} AMBIGUOUS identities excluded.` : ''}`,
    },
    { label: 'Identity units remaining after review', value: String(c.remaining_identity_units_after_review), kind: 'reviewed', note: c.remaining_identity_units_note },
    { label: 'Tracklets without a canonical identity', value: String(c.unresolved_tracklets), kind: 'reviewed', note: 'Not a count of different people.' },
    { label: 'Independently established player count', value: c.independently_established_player_count, kind: 'unknown' },
  ]
}

/** Seconds as "12.3 s" or "4 min 05 s" for stage durations. */
export function durationText(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return 'Not measured'
  if (seconds < 120) return `${seconds.toFixed(seconds < 10 ? 2 : 1)} s`
  const m = Math.floor(seconds / 60)
  return `${m} min ${String(Math.round(seconds - 60 * m)).padStart(2, '0')} s`
}

/** The unsupported football metrics, always listed as unavailable (never estimated). */
export function unsupportedMetricRows(a: Pick<MatchAnalytics, 'unsupported_metrics'>): Array<{ metric: string; reason: string }> {
  return Object.entries(a.unsupported_metrics).map(([metric, reason]) => ({ metric: metric.replace(/_/g, ' '), reason }))
}

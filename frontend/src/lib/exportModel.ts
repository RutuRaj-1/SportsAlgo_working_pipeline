// Phase 9B: structured exports (pure). Pages come from GET /matches/{m}/exports/{dataset}; every page carries
// provenance.source_fingerprint. A multi-page export aborts when the fingerprint (or total) changes between pages,
// so records from different authoritative revisions are never mixed, and an export is never silently truncated.
import type { ExportPage, MatchAnalytics } from '../types'

export const CLIENT_EXPORT_SCHEMA = 'sportsalgo-export/1.0.0'

// -------------------------------------------------------------------------------------------------------------
// CSV
// -------------------------------------------------------------------------------------------------------------
const FORMULA_START = /^[=+\-@\t\r]/

/**
 * One CSV cell (RFC 4180 quoting). Untrusted text that a spreadsheet would evaluate as a formula (leading = + - @,
 * tab or CR) is prefixed with an apostrophe. Numbers and booleans are written as values; arrays join with ';'.
 */
export function csvCell(value: unknown): string {
  if (value === null || value === undefined) return ''
  let text: string
  if (typeof value === 'number') text = Number.isFinite(value) ? String(value) : ''
  else if (typeof value === 'boolean') text = value ? 'true' : 'false'
  else if (Array.isArray(value)) text = value.map((v) => (typeof v === 'object' && v !== null ? JSON.stringify(v) : String(v))).join(';')
  else if (typeof value === 'object') text = JSON.stringify(value)
  else text = String(value)
  if (typeof value !== 'number' && typeof value !== 'boolean' && FORMULA_START.test(text)) text = `'${text}`
  return /[",\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text
}

export function toCsv(columns: string[], records: Array<Record<string, unknown>>): string {
  const lines = [columns.map(csvCell).join(',')]
  for (const r of records) lines.push(columns.map((c) => csvCell(r[c])).join(','))
  return lines.join('\r\n') + '\r\n'
}

/** Minimal RFC 4180 parser (used to verify round trips). Returns rows of raw cell strings. */
export function parseCsv(text: string): string[][] {
  const rows: string[][] = []
  let row: string[] = []
  let cell = ''
  let quoted = false
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i]
    if (quoted) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          cell += '"'
          i += 1
        } else quoted = false
      } else cell += ch
    } else if (ch === '"') quoted = true
    else if (ch === ',') {
      row.push(cell)
      cell = ''
    } else if (ch === '\r' || ch === '\n') {
      if (ch === '\r' && text[i + 1] === '\n') i += 1
      row.push(cell)
      rows.push(row)
      row = []
      cell = ''
    } else cell += ch
  }
  if (cell !== '' || row.length) {
    row.push(cell)
    rows.push(row)
  }
  return rows
}

// -------------------------------------------------------------------------------------------------------------
// Safety checks (client-side defence in depth; the backend already withholds paths)
// -------------------------------------------------------------------------------------------------------------
const FORBIDDEN_KEYS = /(embedding|feature_vector|prototype_vector|descriptor|swin_feature)/i
const PATH_LIKE = /([A-Za-z]:[\\/])|(\\\\)|(^\/(home|Users|mnt|var)\/)|(sportsalgo_local)/i

/** Drop any embedding-like fields (never exported) and refuse records that carry filesystem paths. */
export function scrubRecords(records: Array<Record<string, unknown>>): Array<Record<string, unknown>> {
  return records.map((r) => {
    const out: Record<string, unknown> = {}
    for (const [k, v] of Object.entries(r)) {
      if (FORBIDDEN_KEYS.test(k)) continue
      if (typeof v === 'string' && PATH_LIKE.test(v)) throw new ExportIntegrityError('PATH_IN_EXPORT', `Field ${k} looks like a filesystem path.`)
      out[k] = v
    }
    return out
  })
}

/** Every match ID mentioned anywhere in the export must be the exported match. */
export function assertSingleMatch(matchId: string, payload: unknown): void {
  const ids = new Set(JSON.stringify(payload).match(/match_[0-9a-f]{8}\b/g) || [])
  ids.delete(matchId)
  if (ids.size) throw new ExportIntegrityError('UNRELATED_MATCH_DATA', `Export mentions other matches: ${[...ids].join(', ')}`)
}

export class ExportIntegrityError extends Error {
  code: string
  constructor(code: string, message: string) {
    super(message)
    this.code = code
    this.name = 'ExportIntegrityError'
  }
}

// -------------------------------------------------------------------------------------------------------------
// Pinned multi-page collection
// -------------------------------------------------------------------------------------------------------------
export interface CollectedExport {
  meta: Omit<ExportPage, 'records' | 'limit' | 'offset' | 'complete'>
  records: Array<Record<string, unknown>>
  pages: number
}

export async function collectExport(
  fetchPage: (offset: number, limit: number, signal?: AbortSignal) => Promise<ExportPage>,
  options: { pageSize?: number; signal?: AbortSignal; onProgress?: (done: number, total: number) => void; maxPages?: number } = {}
): Promise<CollectedExport> {
  const pageSize = options.pageSize ?? 1000
  const maxPages = options.maxPages ?? 10_000
  let offset = 0
  let first: ExportPage | null = null
  const records: Array<Record<string, unknown>> = []
  let pages = 0
  for (;;) {
    if (options.signal?.aborted) throw new DOMException('Export cancelled', 'AbortError')
    const page = await fetchPage(offset, pageSize, options.signal)
    pages += 1
    if (!first) first = page
    else {
      if (page.provenance.source_fingerprint !== first.provenance.source_fingerprint) {
        throw new ExportIntegrityError(
          'SOURCE_CHANGED_DURING_EXPORT',
          'The source data changed while the export was being collected (a review, proposal or evidence change). Nothing was exported; start the export again.'
        )
      }
      if (page.total !== first.total) throw new ExportIntegrityError('SOURCE_CHANGED_DURING_EXPORT', 'The record count changed during the export.')
    }
    records.push(...page.records)
    options.onProgress?.(records.length, page.total)
    if (page.complete || page.records.length === 0) break
    offset += page.records.length
    if (pages >= maxPages) throw new ExportIntegrityError('EXPORT_TOO_LARGE', 'Too many pages; narrow the export.')
  }
  if (!first) throw new ExportIntegrityError('EMPTY_RESPONSE', 'No export page was returned.')
  if (records.length !== first.total) {
    throw new ExportIntegrityError('INCOMPLETE_EXPORT', `Collected ${records.length} of ${first.total} records; nothing was exported.`)
  }
  const { records: _r, limit: _l, offset: _o, complete: _c, ...meta } = first
  void _r
  void _l
  void _o
  void _c
  return { meta, records: scrubRecords(records), pages }
}

// -------------------------------------------------------------------------------------------------------------
// Files
// -------------------------------------------------------------------------------------------------------------
const SELECTION_TEXT: Record<string, string> = {
  ALL_RECORDS: 'All available records',
  SELECTED_PLAYERS: 'Selected players only',
  SELECTED_TIME_INTERVAL: 'Selected time interval only',
  CURRENT_FILTER: 'Current filtered records',
}

export function selectionText(meta: Pick<CollectedExport['meta'], 'scope'>): string {
  const base = SELECTION_TEXT[meta.scope.record_selection] ?? meta.scope.record_selection
  return meta.scope.revision_kind === 'CURRENT' ? base : `${base} — historical (stale proposal run)`
}

function short(id: string | null | undefined, n = 8): string {
  if (!id) return 'none'
  const tail = id.includes('_') ? id.split('_').slice(1).join('_') : id
  return tail.slice(0, n)
}

/** Meaningful, filesystem-safe filename with match, job and revision identifiers. */
export function exportFilename(dataset: string, meta: Pick<CollectedExport['meta'], 'scope' | 'generated_at'>, ext: 'csv' | 'json' | 'md'): string {
  const s = meta.scope
  const stamp = String(meta.generated_at || '').replace(/[-:]/g, '').slice(0, 15) || 'undated'
  const parts = [
    'sportsalgo', s.match_id, s.job_id, dataset,
    `rev-${short(s.canonical_revision, 8)}`,
    ...(s.proposal_run_id ? [`run-${short(s.proposal_run_id, 8)}`] : []),
    ...(s.record_selection !== 'ALL_RECORDS' ? [s.record_selection.toLowerCase()] : []),
    stamp,
  ]
  return `${parts.join('_').replace(/[^A-Za-z0-9_.-]/g, '-')}.${ext}`
}

/** Provenance document for an export (embedded in JSON; downloaded alongside a CSV). */
export function exportMetadata(dataset: string, c: CollectedExport): Record<string, unknown> {
  return {
    client_export_schema: CLIENT_EXPORT_SCHEMA,
    export_schema_version: c.meta.export_schema_version,
    dataset,
    generated_at: c.meta.generated_at,
    record_count: c.records.length,
    record_selection: selectionText(c.meta),
    scope: c.meta.scope,
    provenance: c.meta.provenance,
    columns: c.meta.columns,
    limitations: c.meta.limitations,
    pinning: `${c.pages} page(s), all with source_fingerprint ${c.meta.provenance.source_fingerprint}`,
  }
}

export function exportJson(dataset: string, c: CollectedExport): string {
  const doc = { metadata: exportMetadata(dataset, c), records: c.records }
  assertSingleMatch(c.meta.scope.match_id, doc)
  return JSON.stringify(doc, null, 2)
}

export function exportCsv(c: CollectedExport): string {
  assertSingleMatch(c.meta.scope.match_id, c.records)
  return toCsv(c.meta.columns, c.records)
}

/** Browser download of text content (no server render, no temporary files). */
export function downloadText(filename: string, text: string, mime: string): void {
  const blob = new Blob([text], { type: `${mime};charset=utf-8` })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.rel = 'noopener'
  document.body.appendChild(a)
  a.click()
  a.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

// -------------------------------------------------------------------------------------------------------------
// Operator report (Markdown) — built only from fetched system data
// -------------------------------------------------------------------------------------------------------------
export interface ReportInput {
  generatedAt: string
  match: { match_id: string; name?: string | null; match_date?: string | null; venue?: string | null }
  sourceVideo: { original_filename?: string; duration_s?: number | null; frame_count?: number | null; fps?: number | null; width?: number | null; height?: number | null; sha256?: string } | null
  analytics: MatchAnalytics
  workflow?: { workflow_id?: string; status?: string; processing_profile?: string; outputs_freshness?: string } | null
  identities: Array<{ display_player_number: number; state: string; member_tracklet_count: number; observed_visible_seconds: number | null; longest_unobserved_gap_seconds: number | null; roster_verified: boolean }>
  videos: Array<{ mode: string; render_id: string; status: string; duration_seconds?: number | null }>
}

const mdEscape = (v: unknown) => String(v ?? '—').replace(/\|/g, '\\|').replace(/\r?\n/g, ' ')

function mdTable(head: string[], rows: unknown[][]): string {
  return [`| ${head.join(' | ')} |`, `| ${head.map(() => '---').join(' | ')} |`, ...rows.map((r) => `| ${r.map(mdEscape).join(' | ')} |`)].join('\n')
}

function pctText(m: { value: number | null; numerator?: number | null; denominator?: number | null; status?: string }): string {
  if (m.status === 'UNDEFINED_EMPTY_DENOMINATOR') return 'Undefined (empty denominator)'
  if (m.value === null) return 'Not available'
  return `${m.value}% (${m.numerator} / ${m.denominator})`
}

export function buildReportMarkdown(r: ReportInput): string {
  const a = r.analytics
  const c = a.counts
  const sv = r.sourceVideo
  const gaps = a.distributions.reappearance_gaps
  const out: string[] = []
  out.push(`# Match analysis report — ${r.match.name || r.match.match_id}`)
  out.push(`Generated ${r.generatedAt} from SportsAlgo system data (match ${r.match.match_id}, job ${a.job_id}). Canonical revision ${a.canonical_revision ?? 'none'}; source fingerprint ${a.provenance.source_fingerprint.slice(0, 16)}.`)
  out.push('> Recognition quality: real-match recognition accuracy is **NOT_MEASURED**. Machine proposals are unreviewed suggestions; similarity scores are uncalibrated and are not probabilities.')
  out.push('## 1. Match and video')
  out.push(mdTable(['Field', 'Value'], [
    ['Match', r.match.name || r.match.match_id], ['Date', r.match.match_date], ['Venue', r.match.venue],
    ['Source video', sv?.original_filename], ['Duration (s)', sv?.duration_s], ['Frames', sv?.frame_count],
    ['Nominal fps', sv?.fps], ['Resolution', sv?.width ? `${sv.width}×${sv.height}` : null],
    ['Media clock', `${a.media_clock.status}${a.media_clock.verified ? ' (verified)' : ' (nominal, unverified)'}`],
  ]))
  out.push('## 2. Processing configuration')
  out.push(mdTable(['Field', 'Value'], [
    ['Workflow', r.workflow?.workflow_id ?? 'none'], ['Workflow status', r.workflow?.status ?? '—'],
    ['Processing profile', r.workflow?.processing_profile ?? '—'],
    ['Proposal run', a.proposal_run_id ?? 'none'], ['Proposal mode / profile', a.proposal_run ? `${a.proposal_run.mode} / ${a.proposal_run.profile ?? '—'}` : '—'],
    ['Experimental recognition', a.proposal_run?.experimental ? 'Yes (EXPERIMENTAL multi-cue profile)' : 'No (conservative appearance-only)'],
    ['Proposal run freshness', a.proposal_run?.freshness?.status ?? '—'],
  ]))
  const st = a.distributions.stage_durations
  out.push('## 3. Processing stages (recorded timings only)')
  out.push(st.rows.length ? mdTable(['Stage', 'Seconds', 'Source'], st.rows.map((s) => [s.key, s.seconds, s.source])) : 'No stage timings recorded.')
  out.push(`CV pipeline total: ${st.cv_total_seconds ?? 'NOT_MEASURED'} s. Peak GPU memory: ${st.peak_vram_mb ?? 'NOT_MEASURED'} MB. Peak CPU RAM: NOT_MEASURED.`)
  out.push('## 4–7. Tracklets and coverage')
  out.push(mdTable(['Metric', 'Value', 'Definition'], [
    ['Stage 9 tracklets', c.source_tracklets.value, c.source_tracklets.definition],
    ['Evidence-eligible', c.evidence_eligible.value, c.evidence_eligible.definition],
    ['Evidence-ineligible', c.evidence_ineligible.value, c.evidence_ineligible.definition],
    ['Machine proposal groups', c.proposal_groups.value, c.proposal_groups.definition],
    ['Machine coverage (automatic)', pctText(c.machine_coverage), c.machine_coverage.definition],
    ['Canonical identities (human)', c.active_canonical_identities.value, c.active_canonical_identities.definition],
    ['Canonical coverage (human-confirmed)', pctText(c.canonical_coverage), c.canonical_coverage.definition],
  ]))
  out.push('### Consolidation')
  const cons = a.consolidation
  out.push(mdTable(['Measure', 'Value', 'Note'], [
    ['Original Stage 9 tracking IDs', cons.original_stage9_tracking_ids, 'Never renumbered.'],
    ['Potential machine consolidation (hypothetical)', cons.potential_machine_consolidation.value ?? cons.potential_machine_consolidation.status, `${cons.potential_machine_consolidation.formula}. Not a confirmed reduction.`],
    ['Reviewed consolidation', cons.reviewed_consolidation.value, cons.reviewed_consolidation.formula],
    ['Identity units after review', cons.remaining_identity_units_after_review, 'Not the number of players.'],
    ['Independently established player count', cons.independently_established_player_count, ''],
  ]))
  out.push('## 8. Unresolved tracklets and reasons')
  out.push(`${c.canonically_unresolved_tracklets.value} tracklets have no canonical identity (not a count of different people). Machine reason codes from the selected run:`)
  out.push(a.distributions.unresolved_reasons.rows.length ? mdTable(['Reason code', 'Tracklets'], a.distributions.unresolved_reasons.rows.map((x) => [x.key, x.count])) : 'No proposal run.')
  out.push('## 9. Appearance gaps (genuine observations, media clock)')
  out.push(gaps.gap_definition)
  out.push(mdTable(['Gap stratum', 'Bounds (s)', 'Candidate relationships', 'Machine-selected links', 'Human-reviewed identity gaps'],
    gaps.buckets.map((b) => [b.label, b.boundary, gaps.series.candidate_relationships.counts[b.bucket_id], gaps.series.machine_selected_links.counts[b.bucket_id], gaps.series.human_reviewed_identity_gaps.counts[b.bucket_id]])))
  out.push('Candidate counts are not successful re-identifications. Independently evaluated relationships: NOT_MEASURED.')
  out.push('## 10. Reviewed persistent identities')
  out.push(r.identities.length
    ? mdTable(['Player', 'State', 'Roster-verified', 'Tracklets', 'Observed visible (s)', 'Longest not-observed gap (s)'],
      r.identities.map((i) => [`P${i.display_player_number}`, i.state, i.roster_verified ? 'Yes' : 'No', i.member_tracklet_count, i.observed_visible_seconds, i.longest_unobserved_gap_seconds]))
    : 'No human-reviewed identities yet. Machine proposals are not shown as identities.')
  out.push('Observed visible duration is camera-visible time, not playing time.')
  out.push('## 11. Annotated video outputs')
  out.push(r.videos.length ? mdTable(['Mode', 'Render', 'Status', 'Duration (s)'], r.videos.map((v) => [v.mode, v.render_id, v.status, v.duration_seconds])) : 'No registered outputs.')
  out.push('## 12. Operational warnings')
  const warnings: string[] = []
  if (!a.media_clock.verified) warnings.push('Times use a NOMINAL_FPS_UNVERIFIED clock.')
  if (a.proposal_run?.freshness?.status === 'STALE') warnings.push('The selected proposal run is STALE.')
  if (a.distributions.evidence_status.stale) warnings.push('Evidence is stale.')
  if (c.open_conflicts.value) warnings.push(`${c.open_conflicts.value} identities have open conflicts (AMBIGUOUS).`)
  if (c.open_quality_issues.value) warnings.push(`${c.open_quality_issues.value} open canonical review issues.`)
  if (a.canonical_projection_status !== 'CURRENT' && a.canonical_projection_status !== 'CONSISTENT') warnings.push(`Canonical projection status: ${a.canonical_projection_status}.`)
  out.push(warnings.length ? warnings.map((w) => `- ${w}`).join('\n') : '- None recorded.')
  out.push('## 13. Recognition-quality evaluation status')
  out.push('- Implemented: tracking, verified evidence, machine proposals (shadow mode), human review, canonical identities, annotated videos.')
  out.push(`- Experimental: ${a.proposal_run?.experimental ? 'the selected run uses an EXPERIMENTAL multi-cue profile.' : 'multi-cue and historical retrieval profiles (not used by this run).'}`)
  out.push('- Independently measured results: none for this match (real-match recognition accuracy NOT_MEASURED).')
  out.push('- Unavailable by design: ' + Object.keys(a.unsupported_metrics).map((k) => k.replace(/_/g, ' ')).join(', ') + '.')
  out.push('### Limitations')
  out.push(a.limitations.map((l) => `- ${l}`).join('\n'))
  return out.join('\n\n') + '\n'
}

// Phase 9A: video modes, output freshness and verified media-clock seeking.
import type { AppearanceGap, JobVideoOutputs, SourceVideoInfo, TrackletAppearance, VideoOutputRow } from '../types'
import type { ComparableOutput, ComparisonMode } from './videoSync'

export const VIDEO_MODES = {
  RAW: { label: 'RAW tracking', description: 'Local tracker IDs only (Track N). No identity information.' },
  PROPOSED: { label: 'PROPOSED (machine)', description: 'Run-scoped machine proposal labels (G001 …). Unresolved tracklets stay unresolved. Not authoritative.' },
  CANONICAL: { label: 'CANONICAL (human-reviewed)', description: 'Persistent player IDs (P1 …) from authoritative human decisions, with their verification status.' },
} as const

export type VideoMode = keyof typeof VIDEO_MODES

export type OutputStatus = 'CURRENT' | 'STALE' | 'HISTORICAL' | 'CORRUPT' | 'UNKNOWN'

/** A stale output is always labelled stale; an older render is never shown as current. */
export function outputStatus(row: Pick<VideoOutputRow, 'integrity_status' | 'freshness' | 'is_current'>): OutputStatus {
  if (row.integrity_status && row.integrity_status !== 'VERIFIED') return 'CORRUPT'
  if (row.freshness?.status === 'STALE') return 'STALE'
  if (row.is_current) return 'CURRENT'
  if (row.freshness?.status === 'CURRENT') return 'HISTORICAL'
  return 'UNKNOWN'
}

export function outputsByMode(rows: VideoOutputRow[]): Record<VideoMode, VideoOutputRow[]> {
  const out: Record<VideoMode, VideoOutputRow[]> = { RAW: [], PROPOSED: [], CANONICAL: [] }
  for (const row of rows) {
    if (row.mode in out) out[row.mode as VideoMode].push(row)
  }
  for (const mode of Object.keys(out) as VideoMode[]) {
    out[mode].sort((a, b) => String(b.created_at || '').localeCompare(String(a.created_at || '')))
  }
  return out
}

/** The output to play by default for a mode: the current one, else none (stale outputs are shown, labelled). */
export function currentOutput(rows: VideoOutputRow[], mode: VideoMode, proposalRunId?: string | null): VideoOutputRow | null {
  return rows.find((r) => r.mode === mode && outputStatus(r) === 'CURRENT'
    && (mode !== 'PROPOSED' || !proposalRunId || r.proposal_run_id === proposalRunId)) ?? null
}

// -------------------------------------------------------------------------------------------------------------
// Seeking: only backend media-clock seconds are used (no frame / fps arithmetic in the client)
// -------------------------------------------------------------------------------------------------------------
export interface SeekTarget {
  seconds: number
  label: string
  clockVerified: boolean
}

export function appearanceSeekTargets(app: Pick<TrackletAppearance, 'first_genuine_seconds' | 'last_genuine_seconds' | 'tracklet_id'>,
                                      clockVerified: boolean, padSeconds = 1): SeekTarget[] {
  const out: SeekTarget[] = []
  if (typeof app.first_genuine_seconds === 'number') {
    out.push({ seconds: Math.max(0, app.first_genuine_seconds - padSeconds), label: 'Just before first appearance', clockVerified })
    out.push({ seconds: app.first_genuine_seconds, label: 'First genuine observation', clockVerified })
  }
  if (typeof app.last_genuine_seconds === 'number') {
    out.push({ seconds: app.last_genuine_seconds, label: 'Last genuine observation', clockVerified })
  }
  return out
}

/** Seek points around a disappearance gap: end of the earlier appearance and start of the later one. */
export function gapSeekTargets(gap: Pick<AppearanceGap, 'from_last_genuine_seconds' | 'to_first_genuine_seconds'>,
                               clockVerified: boolean): { before: SeekTarget | null; after: SeekTarget | null } {
  return {
    before: typeof gap.from_last_genuine_seconds === 'number'
      ? { seconds: gap.from_last_genuine_seconds, label: 'Before the gap (last seen)', clockVerified } : null,
    after: typeof gap.to_first_genuine_seconds === 'number'
      ? { seconds: gap.to_first_genuine_seconds, label: 'After the gap (seen again)', clockVerified } : null,
  }
}

export function clampSeek(seconds: number, duration: number | null | undefined): number {
  if (!Number.isFinite(seconds) || seconds < 0) return 0
  if (typeof duration === 'number' && Number.isFinite(duration) && duration > 0) return Math.min(seconds, duration)
  return seconds
}

/** Whether a media clock status is a verified decoder-PTS clock. */
export function isVerifiedClock(status: string | null | undefined): boolean {
  return typeof status === 'string' && status.toUpperCase().includes('VERIFIED') && !status.toUpperCase().includes('UNVERIFIED')
}

// -------------------------------------------------------------------------------------------------------------
// Phase 9B: output lifecycle, comparison candidates and explicit re-render actions
// -------------------------------------------------------------------------------------------------------------

/** Lifecycle of a mode slot, mapped from the registry and the render-job list (backend contract only). */
export type ModeLifecycle = 'CURRENT' | 'STALE' | 'UNAVAILABLE' | 'RENDERING' | 'FAILED' | 'CORRUPT'

export interface RenderJobLike {
  status: string
  terminal?: boolean
  configuration?: Record<string, unknown> | null
  created_at?: string
  error_message?: string | null
}

export function modeLifecycle(job: Pick<JobVideoOutputs, 'videos'> | undefined, mode: VideoMode, renderJobs: RenderJobLike[] = [],
                              proposalRunId?: string | null): { status: ModeLifecycle; detail: string | null } {
  const ofMode = renderJobs.filter((j) => (j.configuration as any)?.mode === mode
    && (mode !== 'PROPOSED' || !proposalRunId || (j.configuration as any)?.proposal_run_id === proposalRunId))
  if (ofMode.some((j) => !j.terminal)) return { status: 'RENDERING', detail: 'A render is running in the background.' }
  const rows = (job?.videos || []).filter((r) => r.mode === mode && (mode !== 'PROPOSED' || !proposalRunId || r.proposal_run_id === proposalRunId))
  const statuses = rows.map(outputStatus)
  if (statuses.includes('CURRENT')) return { status: 'CURRENT', detail: null }
  const latestJob = [...ofMode].sort((a, b) => String(a.created_at || '').localeCompare(String(b.created_at || ''))).pop()
  if (latestJob && latestJob.status === 'failed') return { status: 'FAILED', detail: latestJob.error_message || 'The last render failed.' }
  if (statuses.includes('STALE') || statuses.includes('HISTORICAL')) {
    return { status: 'STALE', detail: 'Only outputs made from an earlier identity or proposal state exist.' }
  }
  if (statuses.length && statuses.every((s) => s === 'CORRUPT')) return { status: 'CORRUPT', detail: 'Every output failed checksum verification.' }
  return { status: 'UNAVAILABLE', detail: 'No output of this mode has been rendered.' }
}

/** What the operator may explicitly request for a mode (never started automatically). */
export function rerenderAction(lifecycle: ModeLifecycle, mode: VideoMode, hasCurrentRun: boolean): { allowed: boolean; label: string; reason: string | null } {
  if (lifecycle === 'RENDERING') return { allowed: false, label: `Render ${mode}`, reason: 'A render is already running.' }
  if (mode === 'PROPOSED' && !hasCurrentRun) return { allowed: false, label: 'Render PROPOSED', reason: 'No CURRENT proposal run; regenerate proposals first.' }
  if (lifecycle === 'CURRENT') return { allowed: true, label: `Render ${mode} again`, reason: 'An identical request reuses the existing output.' }
  if (lifecycle === 'STALE') return { allowed: true, label: `Re-render ${mode} (required)`, reason: 'Existing outputs are kept as historical.' }
  if (lifecycle === 'FAILED') return { allowed: true, label: `Retry ${mode} render`, reason: null }
  return { allowed: true, label: `Render ${mode}`, reason: null }
}

export function comparableFromRender(row: VideoOutputRow, matchId: string, label?: string): ComparableOutput {
  return {
    key: row.render_id,
    mode: row.mode as ComparisonMode,
    matchId: row.match_id || matchId,
    jobId: row.job_id ?? null,
    sourceVideoSha256: row.source_video_sha256 ?? null,
    frameCount: row.output?.frame_count ?? null,
    fps: row.output?.fps ?? null,
    timing: row.media_timing?.timing ?? null,
    integrity: (row.integrity_status as ComparableOutput['integrity']) || 'UNREADABLE',
    label: label || `${row.mode} · ${row.render_id.slice(0, 10)}`,
  }
}

export function comparableFromSource(source: SourceVideoInfo, matchId: string): ComparableOutput {
  return {
    key: 'source',
    mode: 'SOURCE',
    matchId,
    jobId: null,
    sourceVideoSha256: source.sha256 ?? null,
    frameCount: source.frame_count ?? null,
    fps: source.fps ?? null,
    timing: null,
    integrity: source.available ? 'AVAILABLE' : 'UNAVAILABLE',
    label: 'Original source video',
  }
}

/** Outputs the comparison player can offer for a job: the source video plus every playable render (newest first). */
export function comparisonCandidates(job: JobVideoOutputs | undefined, source: SourceVideoInfo | undefined, matchId: string): {
  playable: Array<{ output: ComparableOutput; row: VideoOutputRow | null; status: OutputStatus | 'SOURCE' }>
  excluded: Array<{ key: string; reason: string }>
} {
  const playable: Array<{ output: ComparableOutput; row: VideoOutputRow | null; status: OutputStatus | 'SOURCE' }> = []
  const excluded: Array<{ key: string; reason: string }> = []
  if (source?.available) playable.push({ output: comparableFromSource(source, matchId), row: null, status: 'SOURCE' })
  else excluded.push({ key: 'source', reason: `Source video unavailable: ${source?.reason || 'unknown'}` })
  const byMode = outputsByMode(job?.videos || [])
  for (const mode of ['RAW', 'PROPOSED', 'CANONICAL'] as const) {
    for (const row of byMode[mode]) {
      const st = outputStatus(row)
      if (st === 'CORRUPT') excluded.push({ key: row.render_id, reason: `${mode} ${row.render_id}: failed integrity verification` })
      else playable.push({ output: comparableFromRender(row, matchId, `${VIDEO_MODES[mode].label} · ${st.toLowerCase()} · ${row.render_id.slice(3, 11)}`), row, status: st })
    }
  }
  return { playable, excluded }
}

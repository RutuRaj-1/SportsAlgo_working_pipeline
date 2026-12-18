// Phase 9A: video modes, output freshness and verified media-clock seeking.
import type { AppearanceGap, TrackletAppearance, VideoOutputRow } from '../types'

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

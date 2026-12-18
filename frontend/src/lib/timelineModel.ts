// Phase 9B: interactive appearance timeline model (pure). Times are backend media-clock seconds only.
//
// Lanes come from a canonical identity timeline (appearances) or a proposal group timeline (members). Each lane has
// the tracklet's full extent (includes synthetic / interpolated rows) and its genuine intervals (real detections).
// Gaps keep the backend kind: NOT_OBSERVED ("Not observed" — never "left the pitch"), TRACKLET_BOUNDARY (tracker
// hand-over), OVERLAP or UNKNOWN. Rendering is bounded: intervals closer than one pixel are merged per lane.

export interface TimeInterval {
  start: number
  end: number
}

export interface TimelineLane {
  trackletId: string
  jobId?: string
  label: string
  extent: TimeInterval | null // full extent incl. synthetic rows
  genuine: TimeInterval[]
  genuineIntervalCount: number
  intervalsTruncated: boolean
  syntheticRowCount: number
  firstGenuine: number | null
  lastGenuine: number | null
  role?: string | null
  issues?: unknown[]
}

export interface GapMarker {
  fromTrackletId: string
  toTrackletId: string
  from: number | null
  to: number | null
  seconds: number | null
  kind: string
  label: string
}

export const GAP_KIND_LABELS: Record<string, string> = {
  NOT_OBSERVED: 'Not observed',
  TRACKLET_BOUNDARY: 'Tracker hand-over',
  OVERLAP: 'Overlap',
  UNKNOWN: 'Unknown gap',
}

export function gapLabel(kind: string | null | undefined): string {
  return GAP_KIND_LABELS[String(kind || 'UNKNOWN')] ?? String(kind)
}

type AnyRecord = Record<string, any>

function num(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null
}

/** Lanes from canonical `appearances[]` or proposal `members[]` (identical tracklet timeline shape). */
export function buildLanes(rows: AnyRecord[]): TimelineLane[] {
  return rows.map((r) => {
    const fe = r.full_extent || {}
    const extentStart = num(fe.first_seconds)
    const extentEnd = num(fe.last_seconds)
    const genuine: TimeInterval[] = (r.genuine_intervals || [])
      .map((iv: AnyRecord) => ({ start: num(iv.start_seconds), end: num(iv.end_seconds) }))
      .filter((iv: { start: number | null; end: number | null }) => iv.start !== null && iv.end !== null) as TimeInterval[]
    return {
      trackletId: String(r.tracklet_id),
      jobId: r.job_id,
      label: `${r.tracklet_id}${r.source_track_id != null ? ` (track ${r.source_track_id})` : ''}`,
      extent: extentStart !== null && extentEnd !== null ? { start: extentStart, end: extentEnd } : null,
      genuine,
      genuineIntervalCount: Number(r.genuine_interval_count ?? genuine.length),
      intervalsTruncated: Boolean(r.intervals_truncated),
      syntheticRowCount: Number(fe.synthetic_row_count ?? 0),
      firstGenuine: num(r.first_genuine_seconds),
      lastGenuine: num(r.last_genuine_seconds),
      role: r.role ?? null,
      issues: r.review_issues ?? [],
    }
  })
}

export function gapMarkers(gaps: AnyRecord[]): GapMarker[] {
  return gaps.map((g) => ({
    fromTrackletId: String(g.from_tracklet_id),
    toTrackletId: String(g.to_tracklet_id),
    from: num(g.from_last_genuine_seconds),
    to: num(g.to_first_genuine_seconds),
    seconds: num(g.genuine_gap_seconds),
    kind: String(g.gap_kind || 'UNKNOWN'),
    label: gapLabel(g.gap_kind),
  }))
}

/** Overall time bounds of the lanes (full extents and genuine intervals), padded slightly. */
export function laneBounds(lanes: TimelineLane[], padSeconds = 1): TimeInterval {
  let lo = Infinity
  let hi = -Infinity
  for (const l of lanes) {
    for (const iv of [l.extent, ...l.genuine]) {
      if (!iv) continue
      lo = Math.min(lo, iv.start)
      hi = Math.max(hi, iv.end)
    }
  }
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return { start: 0, end: 1 }
  return { start: Math.max(0, lo - padSeconds), end: hi + padSeconds }
}

// -------------------------------------------------------------------------------------------------------------
// Viewport: zoom, pan, mapping
// -------------------------------------------------------------------------------------------------------------
export const MIN_SPAN_SECONDS = 0.5

export function clampViewport(vp: TimeInterval, bounds: TimeInterval, minSpan = MIN_SPAN_SECONDS): TimeInterval {
  const full = bounds.end - bounds.start
  let span = Math.min(Math.max(vp.end - vp.start, Math.min(minSpan, full)), full)
  let start = vp.start
  if (start < bounds.start) start = bounds.start
  if (start + span > bounds.end) start = bounds.end - span
  if (span <= 0) span = full
  return { start, end: start + span }
}

/** Zoom by `factor` (< 1 zooms in) around `anchor` seconds (kept at the same screen position). */
export function zoomViewport(vp: TimeInterval, factor: number, anchor: number, bounds: TimeInterval): TimeInterval {
  const span = vp.end - vp.start
  const newSpan = span * factor
  const ratio = span > 0 ? (anchor - vp.start) / span : 0.5
  const start = anchor - ratio * newSpan
  return clampViewport({ start, end: start + newSpan }, bounds)
}

/** Pan by a fraction of the visible span (positive = later). */
export function panViewport(vp: TimeInterval, fraction: number, bounds: TimeInterval): TimeInterval {
  const shift = (vp.end - vp.start) * fraction
  return clampViewport({ start: vp.start + shift, end: vp.end + shift }, bounds)
}

export function timeToX(t: number, vp: TimeInterval, width: number): number {
  const span = vp.end - vp.start
  return span > 0 ? ((t - vp.start) / span) * width : 0
}

export function xToTime(x: number, vp: TimeInterval, width: number): number {
  return width > 0 ? vp.start + (x / width) * (vp.end - vp.start) : vp.start
}

/** A selected range, ordered and clamped to bounds (null when it is narrower than a frame-ish minimum). */
export function normaliseRange(a: number, b: number, bounds: TimeInterval, minSeconds = 0.05): TimeInterval | null {
  const start = Math.max(bounds.start, Math.min(a, b))
  const end = Math.min(bounds.end, Math.max(a, b))
  return end - start >= minSeconds ? { start, end } : null
}

/**
 * Bounded rendering: intervals visible in the viewport, clipped, with neighbours closer than `minPx` merged.
 * The output never exceeds roughly `width / minPx` elements regardless of how many intervals a lane has.
 */
export function aggregateIntervals(intervals: TimeInterval[], vp: TimeInterval, width: number, minPx = 1): TimeInterval[] {
  const secondsPerPx = width > 0 ? (vp.end - vp.start) / width : Infinity
  const mergeGap = secondsPerPx * minPx
  const out: TimeInterval[] = []
  const sorted = intervals
    .filter((iv) => iv.end >= vp.start && iv.start <= vp.end)
    .map((iv) => ({ start: Math.max(iv.start, vp.start), end: Math.min(iv.end, vp.end) }))
    .sort((a, b) => a.start - b.start)
  for (const iv of sorted) {
    const last = out[out.length - 1]
    if (last && iv.start - last.end <= mergeGap) last.end = Math.max(last.end, iv.end)
    else out.push({ ...iv })
  }
  return out
}

// -------------------------------------------------------------------------------------------------------------
// Navigation
// -------------------------------------------------------------------------------------------------------------
export interface AppearanceStop {
  seconds: number
  trackletId: string
  kind: 'first_genuine' | 'last_genuine'
}

/** Every first genuine observation (appearance starts), chronologically. */
export function appearanceStops(lanes: TimelineLane[]): AppearanceStop[] {
  return lanes
    .filter((l) => l.firstGenuine !== null)
    .map((l) => ({ seconds: l.firstGenuine as number, trackletId: l.trackletId, kind: 'first_genuine' as const }))
    .sort((a, b) => a.seconds - b.seconds || a.trackletId.localeCompare(b.trackletId))
}

const EPS = 0.05

export function nextAppearance(t: number, stops: AppearanceStop[]): AppearanceStop | null {
  return stops.find((s) => s.seconds > t + EPS) ?? null
}

export function previousAppearance(t: number, stops: AppearanceStop[]): AppearanceStop | null {
  for (let i = stops.length - 1; i >= 0; i -= 1) if (stops[i].seconds < t - EPS) return stops[i]
  return null
}

/** Clock label for any displayed time: verified decoder-PTS or explicitly nominal. */
export function clockQualifier(verified: boolean | null | undefined): string {
  return verified ? 'verified media clock' : 'NOMINAL (unverified clock)'
}

// -------------------------------------------------------------------------------------------------------------
// Keyboard
// -------------------------------------------------------------------------------------------------------------
export type TimelineKeyAction =
  | { type: 'pan'; fraction: number }
  | { type: 'zoom'; factor: number }
  | { type: 'reset' }
  | { type: 'appearance'; direction: 1 | -1 }
  | { type: 'seek-cursor' }
  | null

export function timelineKeyAction(key: string, shift = false): TimelineKeyAction {
  switch (key) {
    case 'ArrowLeft':
      return { type: 'pan', fraction: shift ? -0.5 : -0.1 }
    case 'ArrowRight':
      return { type: 'pan', fraction: shift ? 0.5 : 0.1 }
    case '+':
    case '=':
      return { type: 'zoom', factor: 0.5 }
    case '-':
    case '_':
      return { type: 'zoom', factor: 2 }
    case '0':
    case 'Home':
      return { type: 'reset' }
    case 'n':
    case ']':
      return { type: 'appearance', direction: 1 }
    case 'p':
    case '[':
      return { type: 'appearance', direction: -1 }
    case 'Enter':
      return { type: 'seek-cursor' }
    default:
      return null
  }
}

export type PlayerKeyAction =
  | { type: 'toggle' }
  | { type: 'step'; seconds: number }
  | { type: 'appearance'; direction: 1 | -1 }
  | { type: 'rate'; delta: number }
  | null

export function playerKeyAction(key: string): PlayerKeyAction {
  switch (key) {
    case ' ':
    case 'k':
      return { type: 'toggle' }
    case 'j':
      return { type: 'step', seconds: -5 }
    case 'l':
      return { type: 'step', seconds: 5 }
    case ',':
      return { type: 'step', seconds: -1 / 30 }
    case '.':
      return { type: 'step', seconds: 1 / 30 }
    case 'n':
      return { type: 'appearance', direction: 1 }
    case 'p':
      return { type: 'appearance', direction: -1 }
    case '>':
      return { type: 'rate', delta: 0.25 }
    case '<':
      return { type: 'rate', delta: -0.25 }
    default:
      return null
  }
}

export const PLAYBACK_RATES = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2] as const

export function nextRate(current: number, delta: number): number {
  const target = current + delta
  return PLAYBACK_RATES.reduce((best, r) => (Math.abs(r - target) < Math.abs(best - target) ? r : best), 1 as number)
}

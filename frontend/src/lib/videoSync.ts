// Phase 9B: identity-aware video comparison — synchronisation compatibility and a leader/follower controller.
//
// Compatibility is decided from registered provenance only (never assumed from file names or durations):
//   * every output must belong to the same match, the same source video (sha256) and, for renders, the same CV job;
//   * renders publish `media_timing.timing`: SOURCE_FRAME_RATE_PRESERVED (constant-frame-rate source: render time t
//     shows the same source frame as the source video at time t) or NOMINAL_FPS_RETIMED (variable-frame-rate source
//     re-timed at the nominal rate: render time differs from source decoder time);
//   * two renders of the same job with the same frame count and timing show the same frame index at the same time
//     (FRAME_ALIGNED when re-timed — times are nominal);
//   * anything else is UNSYNCHRONISED and is played independently; no synchronisation claim is made for it.
//
// The controller listens to the LEADER for play/pause/seek/rate/buffering, and to followers only for their own
// buffering/error/end state. Follower events are never forwarded to the leader, which prevents feedback loops.
// Drift is corrected only above SYNC_TOLERANCE_SECONDS so negligible drift never triggers repeated seeks.

/** Drift tolerance: 0.1 s = 3 frames at 30 fps, 2.5 frames at 25 fps. Below it no correction is issued. */
export const SYNC_TOLERANCE_SECONDS = 0.1

export type ComparisonMode = 'SOURCE' | 'RAW' | 'PROPOSED' | 'CANONICAL'

export interface ComparableOutput {
  key: string
  mode: ComparisonMode
  matchId: string
  jobId: string | null // null for the registered source video
  sourceVideoSha256: string | null
  frameCount: number | null
  fps: number | null
  timing: string | null // render media_timing.timing; null for the source video
  integrity: 'VERIFIED' | 'CORRUPT' | 'UNREADABLE' | 'AVAILABLE' | 'UNAVAILABLE'
  label: string
}

export type SyncCompatibility = 'SYNCHRONISED' | 'FRAME_ALIGNED' | 'UNSYNCHRONISED'

export interface CompatibilityResult {
  status: SyncCompatibility
  reasons: string[]
}

export const SYNC_REASON_TEXT: Record<string, string> = {
  DIFFERENT_MATCH: 'Outputs belong to different matches.',
  DIFFERENT_SOURCE_JOB: 'Outputs were rendered from different CV jobs; they are not the same tracking run.',
  DIFFERENT_SOURCE_VIDEO: 'Outputs were made from different source videos.',
  PROVENANCE_UNAVAILABLE: 'Source-video provenance is missing for at least one output.',
  FRAME_COUNT_MISMATCH: 'Frame counts differ, so equal timestamps do not show equal frames.',
  MEDIA_TIMING_UNKNOWN: 'The render does not record its media timing (older render).',
  TIMING_MISMATCH: 'One render preserved source timing and the other was re-timed.',
  FPS_MISMATCH: 'Re-timed renders use different nominal frame rates.',
  NOMINAL_RETIMED_RENDER:
    'The render was re-timed at the nominal frame rate (variable-frame-rate source); its times do not equal source decoder times.',
  OUTPUT_NOT_PLAYABLE: 'The output failed integrity verification or is unavailable.',
}

function pairBase(a: ComparableOutput, b: ComparableOutput): string[] {
  const reasons: string[] = []
  for (const o of [a, b]) {
    if (o.integrity === 'CORRUPT' || o.integrity === 'UNREADABLE' || o.integrity === 'UNAVAILABLE') {
      reasons.push('OUTPUT_NOT_PLAYABLE')
      break
    }
  }
  if (a.matchId !== b.matchId) reasons.push('DIFFERENT_MATCH')
  if (a.jobId && b.jobId && a.jobId !== b.jobId) reasons.push('DIFFERENT_SOURCE_JOB')
  if (!a.sourceVideoSha256 || !b.sourceVideoSha256) reasons.push('PROVENANCE_UNAVAILABLE')
  else if (a.sourceVideoSha256 !== b.sourceVideoSha256) reasons.push('DIFFERENT_SOURCE_VIDEO')
  if (a.frameCount != null && b.frameCount != null && a.frameCount !== b.frameCount) reasons.push('FRAME_COUNT_MISMATCH')
  return reasons
}

/** Whether `follower` can be driven by `leader` at the same media time, and why not. Symmetric. */
export function syncCompatibility(leader: ComparableOutput, follower: ComparableOutput): CompatibilityResult {
  const reasons = pairBase(leader, follower)
  const renders = [leader, follower].filter((o) => o.mode !== 'SOURCE')
  if (renders.some((r) => !r.timing)) reasons.push('MEDIA_TIMING_UNKNOWN')
  if (reasons.length) return { status: 'UNSYNCHRONISED', reasons }
  if (renders.length === 1) {
    // source vs render: only a render that preserved source timing is time-equivalent to the source
    return renders[0].timing === 'SOURCE_FRAME_RATE_PRESERVED'
      ? { status: 'SYNCHRONISED', reasons: [] }
      : { status: 'UNSYNCHRONISED', reasons: ['NOMINAL_RETIMED_RENDER'] }
  }
  if (renders.length === 2) {
    const [a, b] = renders
    if (a.timing !== b.timing) return { status: 'UNSYNCHRONISED', reasons: ['TIMING_MISMATCH'] }
    if (a.timing === 'SOURCE_FRAME_RATE_PRESERVED') return { status: 'SYNCHRONISED', reasons: [] }
    if (a.fps != null && b.fps != null && Math.abs(a.fps - b.fps) > 1e-3) return { status: 'UNSYNCHRONISED', reasons: ['FPS_MISMATCH'] }
    return { status: 'FRAME_ALIGNED', reasons: [] }
  }
  return { status: 'SYNCHRONISED', reasons: [] } // source vs source (same registered video)
}

/** Overall label of a comparison: SYNCHRONISED only when every follower is synchronised to the leader. */
export function comparisonStatus(leader: ComparableOutput, followers: ComparableOutput[]): {
  status: SyncCompatibility
  perFollower: Record<string, CompatibilityResult>
} {
  const perFollower: Record<string, CompatibilityResult> = {}
  let status: SyncCompatibility = 'SYNCHRONISED'
  for (const f of followers) {
    const r = syncCompatibility(leader, f)
    perFollower[f.key] = r
    if (r.status === 'UNSYNCHRONISED') status = 'UNSYNCHRONISED'
    else if (r.status === 'FRAME_ALIGNED' && status === 'SYNCHRONISED') status = 'FRAME_ALIGNED'
  }
  return { status, perFollower }
}

/** Grid columns for N panes at a viewport width: stacked below 768 px, three columns only at >= 1280 px. */
export function comparisonColumns(count: number, viewportWidth: number): 1 | 2 | 3 {
  if (count <= 1 || viewportWidth < 768) return 1
  if (count >= 3 && viewportWidth >= 1280) return 3
  return 2
}

/** Whether a third pane may be offered at this width (three-output comparison needs a large display). */
export function maxPanes(viewportWidth: number): 2 | 3 {
  return viewportWidth >= 1280 ? 3 : 2
}

// -------------------------------------------------------------------------------------------------------------
// Controller
// -------------------------------------------------------------------------------------------------------------
export interface MediaLike {
  currentTime: number
  readonly duration: number
  readonly paused: boolean
  playbackRate: number
  readonly readyState: number
  readonly seeking: boolean
  play(): Promise<void> | void
  pause(): void
  addEventListener(type: string, listener: () => void): void
  removeEventListener(type: string, listener: () => void): void
}

export interface VisibilitySource {
  readonly hidden: boolean
  addEventListener(type: 'visibilitychange', listener: () => void): void
  removeEventListener(type: 'visibilitychange', listener: () => void): void
}

export type ControllerStatus = 'PAUSED' | 'PLAYING' | 'BUFFERING' | 'ENDED' | 'HIDDEN_PAUSED' | 'DESTROYED'

export interface SyncState {
  status: ControllerStatus
  intent: 'playing' | 'paused'
  leaderTime: number
  maxDriftSeconds: number
  corrections: number
  bufferingFollowers: number[]
  erroredFollowers: number[]
  endedFollowers: number[]
}

export interface SyncController {
  state(): SyncState
  /** Drift check (also run on every leader timeupdate). Returns the number of corrections issued. */
  check(): number
  /** Operator play: sets the intent explicitly (never inferred from element state, which internal pauses change). */
  play(): void
  /** Operator pause: sets the intent explicitly, even while an internal buffering pause is pending. */
  pause(): void
  destroy(): void
}

function safePlay(el: MediaLike): void {
  try {
    const p = el.play()
    if (p && typeof (p as Promise<void>).catch === 'function') (p as Promise<void>).catch(() => undefined)
  } catch {
    /* autoplay or decode refusal: reported through the element's error event */
  }
}

function clampTo(t: number, el: MediaLike): number {
  const d = el.duration
  if (!Number.isFinite(t) || t < 0) return 0
  return Number.isFinite(d) && d > 0 ? Math.min(t, d) : t
}

export function createSyncController(options: {
  leader: MediaLike
  followers: MediaLike[]
  tolerance?: number
  visibility?: VisibilitySource | null
  onState?: (s: SyncState) => void
}): SyncController {
  const { leader, followers } = options
  const tolerance = options.tolerance ?? SYNC_TOLERANCE_SECONDS
  let intent: 'playing' | 'paused' = leader.paused ? 'paused' : 'playing'
  let status: ControllerStatus = leader.paused ? 'PAUSED' : 'PLAYING'
  let internalPause = 0 // leader pauses we issued ourselves (buffering / hidden) must not change user intent
  let corrections = 0
  let maxDrift = 0
  let destroyed = false
  const buffering = new Set<number>()
  const errored = new Set<number>()
  const ended = new Set<number>()
  const listeners: Array<[MediaLike | VisibilitySource, string, () => void]> = []

  const emit = () => options.onState?.(api.state())
  const on = (target: MediaLike | VisibilitySource, type: string, fn: () => void) => {
    ;(target as MediaLike).addEventListener(type, fn)
    listeners.push([target, type, fn])
  }
  const active = () => followers.map((f, i) => [f, i] as const).filter(([, i]) => !errored.has(i))

  const alignAll = () => {
    const t = leader.currentTime
    for (const [f, i] of active()) {
      const target = clampTo(t, f)
      if (Number.isFinite(f.duration) && t > f.duration) ended.add(i)
      else ended.delete(i)
      if (Math.abs(f.currentTime - target) > 1e-3) f.currentTime = target
    }
  }

  const pauseLeaderInternally = () => {
    if (!leader.paused) {
      internalPause += 1
      leader.pause()
    }
  }

  const resumeIfReady = () => {
    if (intent === 'playing' && buffering.size === 0 && status !== 'HIDDEN_PAUSED') {
      status = 'PLAYING'
      if (leader.paused) safePlay(leader)
      for (const [f, i] of active()) if (!ended.has(i) && f.paused) safePlay(f)
    }
  }

  const api: SyncController = {
    state: () => ({
      status: destroyed ? 'DESTROYED' : status,
      intent,
      leaderTime: leader.currentTime,
      maxDriftSeconds: maxDrift,
      corrections,
      bufferingFollowers: [...buffering],
      erroredFollowers: [...errored],
      endedFollowers: [...ended],
    }),
    check() {
      if (destroyed) return 0
      let issued = 0
      let worst = 0
      const t = leader.currentTime
      for (const [f, i] of active()) {
        if (f.seeking || f.readyState < 1) continue
        if (Number.isFinite(f.duration) && t > f.duration) {
          ended.add(i)
          if (!f.paused) f.pause()
          continue
        }
        const drift = Math.abs(f.currentTime - t)
        worst = Math.max(worst, drift)
        if (drift > tolerance) {
          f.currentTime = clampTo(t, f)
          issued += 1
        }
        if (f.playbackRate !== leader.playbackRate) f.playbackRate = leader.playbackRate
      }
      maxDrift = worst
      corrections += issued
      if (issued) emit()
      return issued
    },
    play() {
      if (destroyed) return
      intent = 'playing'
      status = buffering.size ? 'BUFFERING' : 'PLAYING'
      if (buffering.size === 0 && leader.paused) safePlay(leader)
      emit()
    },
    pause() {
      if (destroyed) return
      intent = 'paused'
      status = 'PAUSED'
      if (!leader.paused) leader.pause()
      for (const [f] of active()) if (!f.paused) f.pause()
      emit()
    },
    destroy() {
      if (destroyed) return
      destroyed = true
      for (const [target, type, fn] of listeners) (target as MediaLike).removeEventListener(type, fn)
      listeners.length = 0
      emit()
    },
  }

  // --- leader drives ---------------------------------------------------------------------------------------
  on(leader, 'play', () => {
    intent = 'playing'
    status = buffering.size ? 'BUFFERING' : 'PLAYING'
    alignAll()
    for (const [f, i] of active()) if (!ended.has(i)) safePlay(f)
    emit()
  })
  on(leader, 'pause', () => {
    if (internalPause > 0) internalPause -= 1
    else {
      intent = 'paused'
      status = 'PAUSED'
    }
    for (const [f] of active()) if (!f.paused) f.pause()
    alignAll()
    emit()
  })
  on(leader, 'seeked', () => {
    alignAll()
    emit()
  })
  on(leader, 'ratechange', () => {
    for (const [f] of active()) f.playbackRate = leader.playbackRate
    emit()
  })
  on(leader, 'timeupdate', () => {
    api.check()
  })
  on(leader, 'waiting', () => {
    status = 'BUFFERING'
    for (const [f] of active()) if (!f.paused) f.pause()
    emit()
  })
  on(leader, 'playing', () => {
    if (intent === 'playing') {
      status = buffering.size ? 'BUFFERING' : 'PLAYING'
      alignAll()
      for (const [f, i] of active()) if (!ended.has(i) && f.paused && buffering.size === 0) safePlay(f)
    }
    emit()
  })
  on(leader, 'ended', () => {
    status = 'ENDED'
    intent = 'paused'
    for (const [f] of active()) if (!f.paused) f.pause()
    emit()
  })

  // --- followers report only their own state (never forwarded as commands) -------------------------------------
  followers.forEach((f, i) => {
    on(f, 'waiting', () => {
      if (errored.has(i) || ended.has(i)) return
      buffering.add(i)
      if (intent === 'playing') {
        status = 'BUFFERING'
        pauseLeaderInternally()
      }
      emit()
    })
    const ready = () => {
      if (!buffering.has(i)) return
      buffering.delete(i)
      alignAll()
      resumeIfReady()
      emit()
    }
    on(f, 'canplay', ready)
    on(f, 'playing', ready)
    on(f, 'error', () => {
      errored.add(i)
      buffering.delete(i)
      resumeIfReady()
      emit()
    })
    on(f, 'ended', () => {
      ended.add(i)
      emit()
    })
  })

  // --- page visibility: pause everything while hidden; the operator resumes explicitly ---------------------------
  if (options.visibility) {
    const vis = options.visibility
    on(vis, 'visibilitychange', () => {
      if (vis.hidden && intent === 'playing') {
        intent = 'paused'
        status = 'HIDDEN_PAUSED'
        pauseLeaderInternally()
        for (const [f] of active()) if (!f.paused) f.pause()
        emit()
      }
    })
  }
  alignAll()
  return api
}

/** Media-clock text for a comparison header. */
export function syncStatusText(status: SyncCompatibility): string {
  if (status === 'SYNCHRONISED') return 'Synchronised (same source frames at the same media time)'
  if (status === 'FRAME_ALIGNED') return 'Frame-aligned renders (nominal re-timed clock; not decoder time)'
  return 'UNSYNCHRONISED — outputs play independently; no synchronisation is claimed'
}

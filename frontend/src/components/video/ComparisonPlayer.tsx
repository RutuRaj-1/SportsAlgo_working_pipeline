// Phase 9B: identity-aware comparison player (lazy-loaded with the Video outputs page).
// Plays registered outputs only (source video or render download URLs; HTTP byte ranges, preload=metadata — nothing
// is loaded into memory or re-rendered). One pane is the leader; compatible panes follow it through the
// synchronisation controller; incompatible panes play independently and are labelled UNSYNCHRONISED.
import React, { forwardRef, useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState } from 'react'
import { Expand, Pause, Play, SkipBack, SkipForward, StepBack, StepForward } from 'lucide-react'
import { sourceVideoUrl, videoDownloadUrl } from '../../services/api'
import type { VideoOutputRow } from '../../types'
import {
  comparisonColumns,
  comparisonStatus,
  createSyncController,
  maxPanes,
  SYNC_REASON_TEXT,
  SYNC_TOLERANCE_SECONDS,
  syncStatusText,
  type ComparableOutput,
  type SyncState,
} from '../../lib/videoSync'
import { nextAppearance, nextRate, PLAYBACK_RATES, playerKeyAction, previousAppearance, type AppearanceStop } from '../../lib/timelineModel'
import { formatMediaSeconds, shortId } from '../../lib/identityLabels'
import { buttonCls, Tone } from '../common/ui'

export interface ComparisonCandidate {
  output: ComparableOutput
  row: VideoOutputRow | null
  status: string
}

export interface ComparisonHandle {
  seek: (seconds: number) => void
}

const STATUS_TONE: Record<string, string> = { CURRENT: 'emerald', STALE: 'amber', HISTORICAL: 'slate', SOURCE: 'sky', UNKNOWN: 'slate' }

function useViewportWidth(): number {
  const [w, setW] = useState(typeof window === 'undefined' ? 1440 : window.innerWidth)
  useEffect(() => {
    const on = () => setW(window.innerWidth)
    window.addEventListener('resize', on)
    return () => window.removeEventListener('resize', on)
  }, [])
  return w
}

export const ComparisonPlayer = forwardRef<ComparisonHandle, {
  matchId: string
  candidates: ComparisonCandidate[]
  initialKeys: string[]
  stops?: AppearanceStop[]
  clockVerified: boolean
  onTime?: (seconds: number) => void
}>(({ matchId, candidates, initialKeys, stops = [], clockVerified, onTime }, ref) => {
  const width = useViewportWidth()
  const limit = maxPanes(width)
  const byKey = useMemo(() => new Map(candidates.map((c) => [c.output.key, c])), [candidates])
  const [keys, setKeys] = useState<string[]>(() => initialKeys.filter((k) => byKey.has(k)).slice(0, limit))
  const [leaderKey, setLeaderKey] = useState<string>(keys[0] || '')
  const [sync, setSync] = useState<SyncState | null>(null)
  const [time, setTime] = useState(0)
  const [duration, setDuration] = useState(0)
  const [paused, setPaused] = useState(true)
  const [rate, setRate] = useState(1)
  const [errors, setErrors] = useState<Record<string, string>>({})
  const els = useRef(new Map<string, HTMLVideoElement>())
  const controller = useRef<ReturnType<typeof createSyncController> | null>(null)
  const box = useRef<HTMLDivElement>(null)
  const [mounted, setMounted] = useState(0)
  // One stable ref callback per pane key (an inline callback would re-run on every render).
  const refCallbacks = useRef(new Map<string, (el: HTMLVideoElement | null) => void>())
  const refFor = (k: string) => {
    let fn = refCallbacks.current.get(k)
    if (!fn) {
      fn = (el: HTMLVideoElement | null) => {
        if (el) els.current.set(k, el)
        else els.current.delete(k)
        setMounted((m) => m + 1)
      }
      refCallbacks.current.set(k, fn)
    }
    return fn
  }

  useEffect(() => {
    setKeys((k) => (k.length > limit ? k.slice(0, limit) : k))
  }, [limit])
  useEffect(() => {
    if (!keys.includes(leaderKey) && keys[0]) setLeaderKey(keys[0])
  }, [keys, leaderKey])

  const leader = byKey.get(leaderKey)?.output
  const followers = keys.filter((k) => k !== leaderKey).map((k) => byKey.get(k)?.output).filter(Boolean) as ComparableOutput[]
  const compat = leader ? comparisonStatus(leader, followers) : null
  const synced = followers.filter((f) => compat?.perFollower[f.key]?.status !== 'UNSYNCHRONISED')

  // (Re)build the controller whenever the pane set, the leader or the element set changes; tear down on unmount.
  useEffect(() => {
    const l = els.current.get(leaderKey)
    if (!l) return
    const fs = synced.map((f) => els.current.get(f.key)).filter(Boolean) as HTMLVideoElement[]
    const ctl = createSyncController({ leader: l, followers: fs, visibility: document, onState: setSync })
    controller.current = ctl
    setSync(ctl.state())
    return () => { ctl.destroy(); if (controller.current === ctl) controller.current = null }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [leaderKey, keys.join('|'), mounted, synced.map((s) => s.key).join('|')])

  const leaderEl = () => els.current.get(leaderKey) || null
  const seek = useCallback((seconds: number) => {
    const el = els.current.get(leaderKey)
    if (!el) return
    el.currentTime = Math.max(0, Number.isFinite(el.duration) ? Math.min(seconds, el.duration) : seconds)
    box.current?.scrollIntoView?.({ block: 'nearest', behavior: 'smooth' })
  }, [leaderKey])
  useImperativeHandle(ref, () => ({ seek }), [seek])

  // Toggle by operator intent, not element state: an internal buffering pause must never turn "Pause" into "Play".
  const toggle = () => {
    const ctl = controller.current
    if (ctl) {
      if (ctl.state().intent === 'playing') ctl.pause()
      else ctl.play()
      return
    }
    const el = leaderEl()
    if (!el) return
    if (el.paused) void el.play().catch(() => undefined)
    else el.pause()
  }
  const jump = (dir: 1 | -1) => {
    const stop = dir > 0 ? nextAppearance(time, stops) : previousAppearance(time, stops)
    if (stop) seek(stop.seconds)
  }
  const setPlaybackRate = (r: number) => {
    const el = leaderEl()
    if (el) el.playbackRate = r
    setRate(r)
  }
  const onKey = (e: React.KeyboardEvent) => {
    if ((e.target as HTMLElement).tagName === 'SELECT' || (e.target as HTMLElement).tagName === 'INPUT') return
    const a = playerKeyAction(e.key)
    if (!a) return
    e.preventDefault()
    if (a.type === 'toggle') toggle()
    else if (a.type === 'step') seek(time + a.seconds)
    else if (a.type === 'appearance') jump(a.direction)
    else if (a.type === 'rate') setPlaybackRate(nextRate(rate, a.delta))
  }
  const fullscreen = () => {
    const el = box.current
    if (el && document.fullscreenEnabled) void el.requestFullscreen().catch(() => undefined)
  }

  const cols = comparisonColumns(keys.length, width)
  const overall = compat?.status ?? 'SYNCHRONISED'

  return (
    <div ref={box} className="space-y-2 bg-slate-950 rounded-lg" onKeyDown={onKey} data-testid="comparison-player">
      <div className="flex flex-wrap items-center gap-2 text-[11px]">
        {Array.from({ length: limit }, (_, slot) => (
          <label key={slot} className="flex items-center gap-1 text-slate-400">
            {slot === 0 ? 'Pane A' : slot === 1 ? 'Pane B' : 'Pane C'}
            <select aria-label={`Comparison pane ${slot + 1}`} value={keys[slot] || ''} className="max-w-[16rem] px-1.5 py-1 rounded bg-slate-900 border border-slate-700 text-white"
              onChange={(e) => {
                const v = e.target.value
                setKeys((k) => {
                  const n = [...k]
                  if (!v) n.splice(slot, 1)
                  else n[slot] = v
                  return [...new Set(n.filter(Boolean))]
                })
                setErrors({})
              }}>
              <option value="">{slot === 0 ? '— choose —' : '— none —'}</option>
              {candidates.map((c) => <option key={c.output.key} value={c.output.key}>{c.output.label}</option>)}
            </select>
          </label>
        ))}
        {keys.length > 1 && (
          <label className="flex items-center gap-1 text-slate-400">Leader
            <select aria-label="Playback leader" value={leaderKey} onChange={(e) => setLeaderKey(e.target.value)} className="px-1.5 py-1 rounded bg-slate-900 border border-slate-700 text-white">
              {keys.map((k) => <option key={k} value={k}>{byKey.get(k)?.output.label}</option>)}
            </select>
          </label>
        )}
      </div>

      {keys.length > 1 && (
        <div className="flex flex-wrap items-center gap-2 text-[11px]" data-testid="sync-status">
          <Tone tone={overall === 'SYNCHRONISED' ? 'emerald' : overall === 'FRAME_ALIGNED' ? 'sky' : 'amber'}>{overall}</Tone>
          <span className="text-slate-400">{syncStatusText(overall)}</span>
          {sync && overall !== 'UNSYNCHRONISED' && <span className="text-slate-500">drift {(sync.maxDriftSeconds * 1000).toFixed(0)} ms (tolerance {SYNC_TOLERANCE_SECONDS * 1000} ms) · corrections {sync.corrections} · {sync.status.toLowerCase()}</span>}
        </div>
      )}

      {keys.length === 0 ? <p className="text-xs text-slate-500">Choose an output for pane A.</p> : (
        <div className={`grid gap-2 ${cols === 3 ? 'grid-cols-3' : cols === 2 ? 'grid-cols-2' : 'grid-cols-1'}`}>
          {keys.map((k) => {
            const cand = byKey.get(k)
            if (!cand) return null
            const isLeader = k === leaderKey
            const comp = compat?.perFollower[k]
            const independent = !isLeader && comp?.status === 'UNSYNCHRONISED'
            const row = cand.row
            const src = row ? videoDownloadUrl(row.download_url) : sourceVideoUrl(matchId)
            return (
              <figure key={k} className="min-w-0 space-y-1 rounded border border-slate-800 p-1.5" data-pane={cand.output.mode}>
                <figcaption className="flex flex-wrap items-center gap-1 text-[11px]">
                  <span className="font-semibold text-slate-200">{cand.output.mode === 'SOURCE' ? 'Original source' : cand.output.mode}</span>
                  <Tone tone={STATUS_TONE[cand.status] || 'slate'}>{cand.status.toLowerCase()}</Tone>
                  {isLeader && keys.length > 1 && <Tone tone="sky">leader</Tone>}
                  {independent && <Tone tone="amber" title={(comp?.reasons || []).map((r) => SYNC_REASON_TEXT[r] || r).join(' ')}>unsynchronised · plays independently</Tone>}
                  {!isLeader && comp?.status === 'FRAME_ALIGNED' && <Tone tone="sky">frame-aligned</Tone>}
                </figcaption>
                <video
                  ref={refFor(k)}
                  src={src}
                  preload="metadata"
                  playsInline
                  muted={!isLeader}
                  controls={independent || keys.length === 1}
                  className="w-full max-h-[48vh] bg-black rounded"
                  aria-label={`${cand.output.label}${isLeader ? ' (leader)' : ''}`}
                  onError={() => setErrors((e) => ({ ...e, [k]: 'This output could not be played (missing file, failed integrity check or unsupported codec).' }))}
                  onTimeUpdate={isLeader ? (e) => { const t = (e.target as HTMLVideoElement).currentTime; setTime(t); onTime?.(t) } : undefined}
                  onSeeked={isLeader ? (e) => { const t = (e.target as HTMLVideoElement).currentTime; setTime(t); onTime?.(t) } : undefined}
                  onLoadedMetadata={isLeader ? (e) => setDuration((e.target as HTMLVideoElement).duration) : undefined}
                  onPlay={isLeader ? () => setPaused(false) : undefined}
                  onPause={isLeader ? () => setPaused(true) : undefined}
                  onRateChange={isLeader ? (e) => setRate((e.target as HTMLVideoElement).playbackRate) : undefined}
                />
                {errors[k] && <p role="alert" className="text-[11px] text-rose-300">{errors[k]}</p>}
                {independent && <p className="text-[10px] text-amber-300">{(comp?.reasons || []).map((r) => SYNC_REASON_TEXT[r] || r).join(' ')}</p>}
                <details className="text-[10px] text-slate-500">
                  <summary className="cursor-pointer">Provenance</summary>
                  <dl className="grid grid-cols-[auto_1fr] gap-x-2 break-all">
                    <dt>Match</dt><dd>{cand.output.matchId}</dd>
                    <dt>Source job</dt><dd>{cand.output.jobId || '— (registered source video)'}</dd>
                    <dt>Mode</dt><dd>{cand.output.mode}</dd>
                    {row && <><dt>Render</dt><dd>{row.render_id}</dd></>}
                    <dt>Source video</dt><dd>{shortId(cand.output.sourceVideoSha256 || '', 16) || 'unknown'}</dd>
                    {row?.proposal_run_id && <><dt>Proposal run</dt><dd>{row.proposal_run_id}</dd></>}
                    {row?.canonical_revision && <><dt>Canonical rev.</dt><dd>{shortId(row.canonical_revision, 16)}</dd></>}
                    <dt>Media timing</dt><dd>{cand.output.timing || (row ? 'not recorded' : 'source decoder time')}</dd>
                    <dt>Frames</dt><dd>{cand.output.frameCount ?? '—'}{cand.output.fps ? ` @ ${cand.output.fps} fps` : ''}</dd>
                    {row && <><dt>Freshness</dt><dd>{row.freshness?.status}{row.freshness?.changed_dependencies?.length ? ` (${row.freshness.changed_dependencies.join(', ')})` : ''}</dd></>}
                    {row && <><dt>Integrity</dt><dd>{row.integrity_status}</dd></>}
                  </dl>
                </details>
              </figure>
            )
          })}
        </div>
      )}

      {keys.length > 1 && (
        <div className="flex flex-wrap items-center gap-1.5 text-[11px]" role="group" aria-label="Shared playback controls">
          {(() => {
            const showPlay = sync ? sync.intent === 'paused' : paused
            return (
              <button type="button" className={buttonCls.secondary} onClick={toggle} aria-label={showPlay ? 'Play all' : 'Pause all'}>
                {showPlay ? <Play className="w-3.5 h-3.5" /> : <Pause className="w-3.5 h-3.5" />}{showPlay ? 'Play' : 'Pause'}</button>
            )
          })()}
          <button type="button" className={buttonCls.ghost} onClick={() => jump(-1)} disabled={!stops.length} aria-label="Previous appearance"><SkipBack className="w-3.5 h-3.5" /></button>
          <button type="button" className={buttonCls.ghost} onClick={() => jump(1)} disabled={!stops.length} aria-label="Next appearance"><SkipForward className="w-3.5 h-3.5" /></button>
          <button type="button" className={buttonCls.ghost} onClick={() => seek(time - 1 / 30)} aria-label="Back one frame (nominal)"><StepBack className="w-3.5 h-3.5" /></button>
          <button type="button" className={buttonCls.ghost} onClick={() => seek(time + 1 / 30)} aria-label="Forward one frame (nominal)"><StepForward className="w-3.5 h-3.5" /></button>
          <input type="range" min={0} max={duration || 0} step={0.01} value={Math.min(time, duration || 0)} aria-label="Shared seek"
            onChange={(e) => seek(Number(e.target.value))} className="flex-1 min-w-[8rem] accent-rose-500" />
          <span className="tabular-nums text-slate-300" data-testid="shared-time">{formatMediaSeconds(time)} / {formatMediaSeconds(duration)}</span>
          <select aria-label="Playback speed" value={rate} onChange={(e) => setPlaybackRate(Number(e.target.value))} className="px-1 py-0.5 rounded bg-slate-900 border border-slate-700 text-white">
            {PLAYBACK_RATES.map((r) => <option key={r} value={r}>{r}×</option>)}
          </select>
          <button type="button" className={buttonCls.ghost} onClick={fullscreen} aria-label="Fullscreen"><Expand className="w-3.5 h-3.5" /></button>
          <Tone tone={clockVerified ? 'emerald' : 'amber'}>{clockVerified ? 'verified media clock' : 'nominal clock (unverified)'}</Tone>
        </div>
      )}
      <p className="text-[10px] text-slate-500">Keys: space/k play-pause · j/l ±5 s · , . ±1 frame (nominal 30 fps) · n/p next/previous appearance · &lt; &gt; speed. Comparisons use registered outputs only; nothing is re-rendered.</p>
    </div>
  )
})
ComparisonPlayer.displayName = 'ComparisonPlayer'

export default ComparisonPlayer

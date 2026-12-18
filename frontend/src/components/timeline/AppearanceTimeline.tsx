// Phase 9B: interactive appearance timeline (SVG). Lanes = member tracklets; hatched bar = full extent including
// synthetic / interpolated rows; solid bars = genuine observations (aggregated to the pixel, so rendering stays
// bounded). Dashed connectors between lanes are gaps labelled with the backend gap kind ("Not observed" never means
// the player left the pitch). Click seeks the video; drag selects a range; keyboard: arrows pan, +/- zoom, 0 reset,
// n/p next/previous appearance, Enter seeks to the cursor.
import React, { useEffect, useId, useMemo, useRef, useState } from 'react'
import { ChevronLeft, ChevronRight, Search, ZoomIn, ZoomOut, RotateCcw } from 'lucide-react'
import {
  aggregateIntervals,
  appearanceStops,
  clockQualifier,
  laneBounds,
  nextAppearance,
  normaliseRange,
  panViewport,
  previousAppearance,
  timelineKeyAction,
  timeToX,
  xToTime,
  zoomViewport,
  type GapMarker,
  type TimeInterval,
  type TimelineLane,
} from '../../lib/timelineModel'
import { formatMediaSeconds } from '../../lib/identityLabels'
import { buttonCls, Tone } from '../common/ui'

const LANE_H = 22
const LABEL_W = 132
const AXIS_H = 18

export interface AppearanceTimelineProps {
  lanes: TimelineLane[]
  gaps: GapMarker[]
  clockVerified: boolean
  currentTime?: number | null
  onSeek?: (seconds: number) => void
  onRange?: (range: TimeInterval | null) => void
  onLaneClick?: (trackletId: string) => void
  title?: string
}

function useWidth(ref: React.RefObject<HTMLElement | null>): number {
  const [width, setWidth] = useState(800)
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const update = () => setWidth(Math.max(240, el.clientWidth))
    update()
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(update) : null
    ro?.observe(el)
    return () => ro?.disconnect()
  }, [ref])
  return width
}

function ticks(vp: TimeInterval, width: number): number[] {
  const span = vp.end - vp.start
  const target = Math.max(2, Math.floor(width / 90))
  const raw = span / target
  const steps = [0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800]
  const step = steps.find((s) => s >= raw) ?? 3600
  const out: number[] = []
  for (let t = Math.ceil(vp.start / step) * step; t <= vp.end; t += step) out.push(Number(t.toFixed(3)))
  return out
}

export function AppearanceTimeline({ lanes, gaps, clockVerified, currentTime, onSeek, onRange, onLaneClick, title }: AppearanceTimelineProps) {
  const wrap = useRef<HTMLDivElement>(null)
  const hatch = `hatch-${useId().replace(/[^a-zA-Z0-9]/g, '')}`
  const total = useWidth(wrap)
  const plotW = Math.max(120, total - LABEL_W - 8)
  const bounds = useMemo(() => laneBounds(lanes, 1), [lanes])
  const [vp, setVp] = useState<TimeInterval>(bounds)
  const [cursor, setCursor] = useState<number | null>(null)
  const [range, setRange] = useState<TimeInterval | null>(null)
  const drag = useRef<{ start: number; moved: boolean } | null>(null)
  const stops = useMemo(() => appearanceStops(lanes), [lanes])
  useEffect(() => setVp(bounds), [bounds.start, bounds.end])

  const height = AXIS_H + lanes.length * LANE_H + 6
  const x = (t: number) => LABEL_W + timeToX(t, vp, plotW)
  const tFromEvent = (e: React.PointerEvent<SVGSVGElement>) => {
    const rect = (e.currentTarget as SVGSVGElement).getBoundingClientRect()
    return xToTime(e.clientX - rect.left - LABEL_W, vp, plotW)
  }
  const now = typeof currentTime === 'number' && Number.isFinite(currentTime) ? currentTime : null
  const go = (dir: 1 | -1) => {
    const ref = now ?? cursor ?? vp.start
    const stop = dir > 0 ? nextAppearance(ref, stops) : previousAppearance(ref, stops)
    if (!stop) return
    setCursor(stop.seconds)
    onSeek?.(stop.seconds)
    if (stop.seconds < vp.start || stop.seconds > vp.end) setVp(panViewport(vp, (stop.seconds - (vp.start + vp.end) / 2) / (vp.end - vp.start), bounds))
  }
  const onKey = (e: React.KeyboardEvent) => {
    const action = timelineKeyAction(e.key, e.shiftKey)
    if (!action) return
    e.preventDefault()
    if (action.type === 'pan') setVp(panViewport(vp, action.fraction, bounds))
    else if (action.type === 'zoom') setVp(zoomViewport(vp, action.factor, cursor ?? now ?? (vp.start + vp.end) / 2, bounds))
    else if (action.type === 'reset') setVp(bounds)
    else if (action.type === 'appearance') go(action.direction)
    else if (action.type === 'seek-cursor') onSeek?.(cursor ?? (vp.start + vp.end) / 2)
  }
  const laneIndex = new Map(lanes.map((l, i) => [l.trackletId, i]))

  return (
    <div className="space-y-1.5" ref={wrap}>
      <div className="flex flex-wrap items-center gap-1 text-[11px] text-slate-400">
        {title && <span className="font-semibold text-slate-200 mr-1">{title}</span>}
        <button type="button" className={buttonCls.ghost} onClick={() => go(-1)} aria-label="Previous appearance"><ChevronLeft className="w-3 h-3" />Prev appearance</button>
        <button type="button" className={buttonCls.ghost} onClick={() => go(1)} aria-label="Next appearance">Next appearance<ChevronRight className="w-3 h-3" /></button>
        <button type="button" className={buttonCls.ghost} onClick={() => setVp(zoomViewport(vp, 0.5, cursor ?? now ?? (vp.start + vp.end) / 2, bounds))} aria-label="Zoom in"><ZoomIn className="w-3 h-3" /></button>
        <button type="button" className={buttonCls.ghost} onClick={() => setVp(zoomViewport(vp, 2, (vp.start + vp.end) / 2, bounds))} aria-label="Zoom out"><ZoomOut className="w-3 h-3" /></button>
        <button type="button" className={buttonCls.ghost} onClick={() => setVp(panViewport(vp, -0.25, bounds))} aria-label="Pan earlier">◀</button>
        <button type="button" className={buttonCls.ghost} onClick={() => setVp(panViewport(vp, 0.25, bounds))} aria-label="Pan later">▶</button>
        <button type="button" className={buttonCls.ghost} onClick={() => { setVp(bounds); setRange(null); onRange?.(null) }} aria-label="Reset view"><RotateCcw className="w-3 h-3" /></button>
        {range && <button type="button" className={buttonCls.ghost} onClick={() => setVp(range)} aria-label="Zoom to selected range"><Search className="w-3 h-3" />Zoom to range</button>}
        <span className="ml-auto">{formatMediaSeconds(vp.start)} – {formatMediaSeconds(vp.end)}</span>
        <Tone tone={clockVerified ? 'emerald' : 'amber'}>{clockQualifier(clockVerified)}</Tone>
      </div>
      <svg
        role="application"
        aria-label={`Appearance timeline, ${lanes.length} tracklets. Arrow keys pan, plus and minus zoom, n and p jump between appearances, Enter seeks.`}
        tabIndex={0}
        width={total}
        height={height}
        onKeyDown={onKey}
        className="block max-w-full rounded border border-slate-800 bg-slate-950 focus:outline-none focus-visible:ring-2 focus-visible:ring-rose-400 cursor-crosshair select-none"
        onPointerDown={(e) => {
          const t = tFromEvent(e)
          if (t < vp.start) return
          ;(e.currentTarget as SVGSVGElement).setPointerCapture?.(e.pointerId)
          drag.current = { start: t, moved: false }
          setCursor(t)
        }}
        onPointerMove={(e) => {
          if (!drag.current) return
          const t = tFromEvent(e)
          if (Math.abs(timeToX(t, vp, plotW) - timeToX(drag.current.start, vp, plotW)) > 4) drag.current.moved = true
          if (drag.current.moved) setRange(normaliseRange(drag.current.start, t, bounds))
        }}
        onPointerUp={(e) => {
          const d = drag.current
          drag.current = null
          if (!d) return
          const t = tFromEvent(e)
          if (d.moved) {
            const r = normaliseRange(d.start, t, bounds)
            setRange(r)
            onRange?.(r)
          } else onSeek?.(Math.max(bounds.start, Math.min(bounds.end, t)))
        }}
      >
        <defs>
          <pattern id={hatch} width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="6" height="6" fill="#0f172a" />
            <line x1="0" y1="0" x2="0" y2="6" stroke="#64748b" strokeWidth="2" />
          </pattern>
        </defs>
        {ticks(vp, plotW).map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={AXIS_H - 4} y2={height} stroke="#1e293b" strokeWidth={1} />
            <text x={x(t)} y={11} fill="#94a3b8" fontSize={10} textAnchor="middle">{formatMediaSeconds(t)}</text>
          </g>
        ))}
        {range && <rect x={x(range.start)} y={AXIS_H} width={Math.max(1, x(range.end) - x(range.start))} height={height - AXIS_H} fill="#38bdf8" opacity={0.12} />}
        {lanes.map((l, i) => {
          const y = AXIS_H + i * LANE_H
          const bars = aggregateIntervals(l.genuine, vp, plotW, 1)
          return (
            <g key={l.trackletId}>
              <text x={4} y={y + 14} fill="#cbd5e1" fontSize={10} className={onLaneClick ? 'cursor-pointer' : ''}
                onClick={() => onLaneClick?.(l.trackletId)}>{l.label.length > 22 ? `${l.label.slice(0, 21)}…` : l.label}</text>
              {l.extent && l.extent.end >= vp.start && l.extent.start <= vp.end && (
                <rect x={x(Math.max(l.extent.start, vp.start))} y={y + 7} height={8}
                  width={Math.max(1, x(Math.min(l.extent.end, vp.end)) - x(Math.max(l.extent.start, vp.start)))}
                  fill={`url(#${hatch})`} rx={2}>
                  <title>{`${l.trackletId} full extent ${formatMediaSeconds(l.extent.start)}–${formatMediaSeconds(l.extent.end)} (includes ${l.syntheticRowCount} synthetic rows)`}</title>
                </rect>
              )}
              {bars.map((b, k) => (
                <rect key={k} x={x(b.start)} y={y + 5} height={12} width={Math.max(1.5, x(b.end) - x(b.start))} fill="#38bdf8" rx={2}>
                  <title>{`${l.trackletId} genuine ${formatMediaSeconds(b.start)}–${formatMediaSeconds(b.end)}`}</title>
                </rect>
              ))}
            </g>
          )
        })}
        {gaps.map((g, k) => {
          const a = laneIndex.get(g.fromTrackletId)
          const b = laneIndex.get(g.toTrackletId)
          if (a === undefined || b === undefined || g.from === null || g.to === null) return null
          const y1 = AXIS_H + a * LANE_H + 11
          const y2 = AXIS_H + b * LANE_H + 11
          const notObserved = g.kind === 'NOT_OBSERVED'
          return (
            <g key={k}>
              <line x1={x(g.from)} y1={y1} x2={x(g.to)} y2={y2} stroke={notObserved ? '#fbbf24' : '#94a3b8'} strokeWidth={1.5} strokeDasharray="4 3" />
              <circle cx={(x(g.from) + x(g.to)) / 2} cy={(y1 + y2) / 2} r={6} fill="transparent">
                <title>{`${g.label}: ${g.seconds !== null ? `${g.seconds.toFixed(2)} s` : 'unknown'} between ${g.fromTrackletId} and ${g.toTrackletId}`}</title>
              </circle>
            </g>
          )
        })}
        {cursor !== null && cursor >= vp.start && cursor <= vp.end && <line x1={x(cursor)} x2={x(cursor)} y1={AXIS_H} y2={height} stroke="#e2e8f0" strokeDasharray="2 2" />}
        {now !== null && now >= vp.start && now <= vp.end && <line x1={x(now)} x2={x(now)} y1={0} y2={height} stroke="#f43f5e" strokeWidth={2} />}
      </svg>
      <div className="flex flex-wrap items-center gap-3 text-[10px] text-slate-500">
        <span className="flex items-center gap-1"><span className="inline-block w-4 h-2.5 rounded-sm bg-sky-400" />genuine observations</span>
        <span className="flex items-center gap-1"><svg width="16" height="10" aria-hidden><rect width="16" height="10" fill={`url(#${hatch})`} /></svg>full extent incl. synthetic / interpolated rows</span>
        <span className="flex items-center gap-1"><span className="inline-block w-4 border-t-2 border-dashed border-amber-400" />not observed (not a confirmed exit)</span>
        <span className="flex items-center gap-1"><span className="inline-block w-4 border-t-2 border-dashed border-slate-400" />tracker hand-over</span>
        <span className="flex items-center gap-1"><span className="inline-block w-0.5 h-3 bg-rose-500" />playback position</span>
        {lanes.some((l) => l.intervalsTruncated) && <Tone tone="amber">some lanes show the first 200 genuine intervals only</Tone>}
        {range && <span>Selected {formatMediaSeconds(range.start)}–{formatMediaSeconds(range.end)}</span>}
      </div>
    </div>
  )
}

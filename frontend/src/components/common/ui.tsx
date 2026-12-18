// Phase 9A shared UI primitives: identifier chips (one visual language per identifier level), state badges,
// panels, loading / error / empty states and the explicit reviewer-name field.
import React, { useEffect, useState } from 'react'
import { AlertTriangle, Info, Loader2, RefreshCw, User } from 'lucide-react'
import { cn } from '../../lib/utils'
import {
  canonicalLabel,
  CANONICAL_STATE_INFO,
  MACHINE_STATUS_INFO,
  shortId,
  trackletLabel,
} from '../../lib/identityLabels'
import { browserStorage, loadReviewerName, reviewerNameProblem, saveReviewerName } from '../../lib/reviewerName'

const TONES: Record<string, string> = {
  emerald: 'bg-emerald-950/60 text-emerald-300 border-emerald-800/60',
  sky: 'bg-sky-950/60 text-sky-300 border-sky-800/60',
  amber: 'bg-amber-950/60 text-amber-300 border-amber-800/60',
  rose: 'bg-rose-950/60 text-rose-300 border-rose-800/60',
  indigo: 'bg-indigo-950/60 text-indigo-300 border-indigo-800/60',
  slate: 'bg-slate-900 text-slate-300 border-slate-700',
}

export function Tone({ tone, children, className, title }: { tone: keyof typeof TONES | string; children: React.ReactNode; className?: string; title?: string }) {
  return (
    <span title={title} className={cn('inline-flex items-center gap-1 px-1.5 py-0.5 rounded border text-[11px] font-medium whitespace-nowrap', TONES[tone] || TONES.slate, className)}>
      {children}
    </span>
  )
}

/** Local tracklet (job-scoped tracker fragment). Dashed outline: it is never a player. */
export function TrackletChip({ id, active, onClick }: { id: string; active?: boolean; onClick?: () => void }) {
  const content = (
    <>
      <span className="text-slate-500">trk</span>
      <span>{trackletLabel(id)}</span>
    </>
  )
  const cls = cn('inline-flex items-center gap-1 px-1.5 py-0.5 rounded border border-dashed text-[11px] font-mono',
    active ? 'border-rose-400 text-rose-200 bg-rose-950/40' : 'border-slate-600 text-slate-200 bg-slate-900/70')
  return onClick ? (
    <button type="button" onClick={onClick} className={cn(cls, 'hover:border-rose-400')} title={id} aria-pressed={active}>{content}</button>
  ) : <span className={cls} title={id}>{content}</span>
}

/** Machine proposal group (run-scoped). Indigo, labelled "machine". */
export function ProposalChip({ label, runId }: { label: string; runId?: string | null }) {
  return (
    <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded border border-indigo-700/70 bg-indigo-950/50 text-[11px] font-mono text-indigo-200"
      title={runId ? `Machine proposal in run ${runId}` : 'Machine proposal'}>
      {label}<span className="text-indigo-400/80 font-sans">machine</span>
    </span>
  )
}

/** Canonical player identity: P-number from the backend, with its state (never "verified" unless VERIFIED). */
export function CanonicalChip({ number, state, cid }: { number: number | null | undefined; state?: string | null; cid?: string | null }) {
  const info = CANONICAL_STATE_INFO[(state || 'UNKNOWN') as keyof typeof CANONICAL_STATE_INFO] ?? CANONICAL_STATE_INFO.UNKNOWN
  return (
    <span className={cn('inline-flex items-center gap-1 px-1.5 py-0.5 rounded border text-[11px] font-semibold', TONES[info.tone])}
      title={`${cid || ''} — ${info.label}`}>
      {canonicalLabel(number)}
      <span className="font-normal opacity-80">{state === 'VERIFIED' ? 'verified' : state === 'PROVISIONAL' ? 'provisional' : state?.toLowerCase()}</span>
    </span>
  )
}

export function MachineStatusBadge({ status, stale }: { status: string; stale?: boolean }) {
  const info = stale ? MACHINE_STATUS_INFO.STALE : MACHINE_STATUS_INFO[status] ?? { label: status, tone: 'slate' as const }
  return <Tone tone={info.tone}>{info.label}</Tone>
}

const REVIEW_STATE_TONE: Record<string, string> = {
  UNREVIEWED: 'slate', IN_REVIEW: 'sky', DEFERRED: 'amber', REJECTED: 'rose', ACCEPTED: 'emerald', PARTIALLY_ACCEPTED: 'amber',
}

export function ReviewStateBadge({ state }: { state: string }) {
  return <Tone tone={REVIEW_STATE_TONE[state] || 'slate'}>{state.replace(/_/g, ' ').toLowerCase()}</Tone>
}

export function IdCode({ id, keep = 10 }: { id: string | null | undefined; keep?: number }) {
  if (!id) return <span className="text-slate-500">—</span>
  return <code className="text-[11px] text-slate-400 font-mono" title={id}>{shortId(id, keep)}</code>
}

export function Panel({ title, subtitle, actions, children, className, bodyClassName }: {
  title?: React.ReactNode; subtitle?: React.ReactNode; actions?: React.ReactNode; children: React.ReactNode
  className?: string; bodyClassName?: string
}) {
  return (
    <section className={cn('bg-slate-900/60 border border-slate-800 rounded-xl', className)}>
      {(title || actions) && (
        <header className="flex flex-wrap items-start justify-between gap-2 px-4 pt-3 pb-2 border-b border-slate-800/80">
          <div className="min-w-0">
            {title && <h2 className="text-sm font-semibold text-white">{title}</h2>}
            {subtitle && <p className="text-[11px] text-slate-400 mt-0.5">{subtitle}</p>}
          </div>
          {actions && <div className="flex items-center gap-2 shrink-0">{actions}</div>}
        </header>
      )}
      <div className={cn('p-4', bodyClassName)}>{children}</div>
    </section>
  )
}

export function LoadingState({ label, slowHint }: { label: string; slowHint?: string }) {
  const [slow, setSlow] = useState(false)
  useEffect(() => {
    const t = window.setTimeout(() => setSlow(true), 3000)
    return () => window.clearTimeout(t)
  }, [])
  return (
    <div className="flex items-center gap-2 text-xs text-slate-400 py-6 justify-center" role="status" aria-live="polite">
      <Loader2 className="w-4 h-4 animate-spin" />
      <span>{label}</span>
      {slow && slowHint && <span className="text-slate-500">— {slowHint}</span>}
    </div>
  )
}

export function ErrorState({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="flex items-start justify-between gap-3 rounded-lg border border-rose-800/60 bg-rose-950/30 p-3 text-xs text-rose-200" role="alert">
      <div className="flex items-start gap-2"><AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" /><span>{message}</span></div>
      {onRetry && (
        <button type="button" onClick={onRetry} className="inline-flex items-center gap-1 px-2 py-1 rounded border border-rose-700 hover:bg-rose-900/40 shrink-0">
          <RefreshCw className="w-3 h-3" /> Retry
        </button>
      )}
    </div>
  )
}

export function EmptyState({ title, children }: { title: string; children?: React.ReactNode }) {
  return (
    <div className="rounded-lg border border-slate-800 bg-slate-950/40 p-4 text-xs text-slate-400 space-y-1">
      <div className="flex items-center gap-2 text-slate-200 font-medium"><Info className="w-4 h-4 text-sky-400" />{title}</div>
      {children && <div className="pl-6">{children}</div>}
    </div>
  )
}

export function Notice({ tone = 'info', children }: { tone?: 'info' | 'warning' | 'success' | 'error'; children: React.ReactNode }) {
  const cls = tone === 'warning' ? 'border-amber-800/60 bg-amber-950/30 text-amber-200'
    : tone === 'success' ? 'border-emerald-800/60 bg-emerald-950/30 text-emerald-200'
      : tone === 'error' ? 'border-rose-800/60 bg-rose-950/30 text-rose-200'
        : 'border-sky-800/60 bg-sky-950/20 text-sky-200'
  return <div className={cn('rounded-lg border p-3 text-xs leading-relaxed', cls)} role={tone === 'error' ? 'alert' : 'status'}>{children}</div>
}

export function MetricTile({ label, value, denominator, note }: { label: string; value: React.ReactNode; denominator?: number | null; note?: string }) {
  return (
    <div className="rounded-lg border border-slate-800 bg-slate-950/40 px-3 py-2" title={note}>
      <div className="text-[11px] text-slate-400">{label}</div>
      <div className="text-lg font-semibold text-white tabular-nums">
        {value === null || value === undefined ? <span className="text-slate-500 text-sm">unavailable</span> : value}
        {typeof denominator === 'number' && <span className="text-xs font-normal text-slate-500"> / {denominator}</span>}
      </div>
    </div>
  )
}

/** Explicit reviewer name (no default). Remembered locally for convenience; it is not authentication. */
export function ReviewerNameField({ value, onChange, compact }: { value: string; onChange: (v: string) => void; compact?: boolean }) {
  useEffect(() => {
    if (!value) {
      const stored = loadReviewerName(browserStorage())
      if (stored) onChange(stored)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])
  const problem = reviewerNameProblem(value)
  return (
    <label className={cn('flex flex-col gap-1 text-[11px] text-slate-400', compact ? '' : 'min-w-[200px]')}>
      <span className="flex items-center gap-1"><User className="w-3 h-3" />Reviewer name (recorded with each decision)</span>
      <input
        value={value}
        onChange={(e) => { onChange(e.target.value); saveReviewerName(browserStorage(), e.target.value) }}
        placeholder="Your name"
        maxLength={120}
        aria-invalid={Boolean(problem)}
        aria-describedby="reviewer-name-help"
        className={cn('px-2 py-1.5 rounded-md bg-slate-950 border text-xs text-white',
          problem ? 'border-amber-700' : 'border-slate-700')}
      />
      <span id="reviewer-name-help" className={problem ? 'text-amber-300' : 'text-slate-500'}>
        {problem || 'Self-asserted (no authentication on this local backend).'}
      </span>
    </label>
  )
}

/** Accessible modal dialog: Escape closes, focus moves into the dialog. */
export function Dialog({ open, title, onClose, children, footer, wide }: {
  open: boolean; title: string; onClose: () => void; children: React.ReactNode; footer?: React.ReactNode; wide?: boolean
}) {
  const ref = React.useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!open) return
    const prev = document.activeElement as HTMLElement | null
    ref.current?.focus()
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => { window.removeEventListener('keydown', onKey); prev?.focus?.() }
  }, [open, onClose])
  if (!open) return null
  return (
    <div className="fixed inset-0 z-50 bg-slate-950/80 flex items-center justify-center p-3" role="presentation" onClick={onClose}>
      <div ref={ref} tabIndex={-1} role="dialog" aria-modal="true" aria-label={title}
        className={cn('w-full max-h-[92vh] overflow-y-auto rounded-xl bg-[#0C1320] border border-slate-700 shadow-2xl outline-none', wide ? 'max-w-4xl' : 'max-w-xl')}
        onClick={(e) => e.stopPropagation()}>
        <div className="px-4 py-3 border-b border-slate-800 flex items-center justify-between">
          <h3 className="text-sm font-semibold text-white">{title}</h3>
          <button type="button" onClick={onClose} className="text-slate-400 hover:text-white text-xs px-2 py-1 rounded hover:bg-slate-800" aria-label="Close dialog">Close</button>
        </div>
        <div className="p-4 space-y-3 text-xs text-slate-300">{children}</div>
        {footer && <div className="px-4 py-3 border-t border-slate-800 flex flex-wrap justify-end gap-2">{footer}</div>}
      </div>
    </div>
  )
}

export const buttonCls = {
  primary: 'inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-rose-600 hover:bg-rose-500 text-white text-xs font-semibold disabled:opacity-40 disabled:cursor-not-allowed focus:outline-none focus-visible:ring-2 focus-visible:ring-rose-400',
  secondary: 'inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-slate-700 bg-slate-900 hover:bg-slate-800 text-slate-200 text-xs font-medium disabled:opacity-40 disabled:cursor-not-allowed focus:outline-none focus-visible:ring-2 focus-visible:ring-slate-400',
  danger: 'inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-rose-700 bg-rose-950/40 hover:bg-rose-900/60 text-rose-200 text-xs font-semibold disabled:opacity-40 disabled:cursor-not-allowed focus:outline-none focus-visible:ring-2 focus-visible:ring-rose-400',
  ghost: 'inline-flex items-center gap-1 px-2 py-1 rounded text-slate-300 hover:text-white hover:bg-slate-800 text-xs disabled:opacity-40 focus:outline-none focus-visible:ring-2 focus-visible:ring-slate-500',
}

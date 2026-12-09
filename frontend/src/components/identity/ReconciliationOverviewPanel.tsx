// frontend/src/components/identity/ReconciliationOverviewPanel.tsx
import React, { useState } from 'react'
import {
  AlertTriangle,
  Database,
  Info,
  Loader2,
  Play,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react'
import type {
  IdentityMemorySummary,
  ProcessingJob,
  ReconciliationModeType,
  ReconciliationRunRequest,
  ReconciliationStatusResponse,
} from '@/types'
import { resolveMemoryHealthUi } from '@/lib/reconciliationState'
import { StatusBadge } from '@/components/ui/StatusBadge'

interface ReconciliationOverviewPanelProps {
  matchId: string
  matchName: string
  jobId: string | null
  completedJobs: ProcessingJob[]
  onSelectJob: (jobId: string) => void
  memorySummary: IdentityMemorySummary | null
  status: ReconciliationStatusResponse | null
  loadingStatus: boolean
  running: boolean
  onRefresh: () => void
  onRunReconciliation: (req: ReconciliationRunRequest) => Promise<void>
}

export const ReconciliationOverviewPanel: React.FC<ReconciliationOverviewPanelProps> = ({
  matchId,
  matchName,
  jobId,
  completedJobs,
  onSelectJob,
  memorySummary,
  status,
  loadingStatus,
  running,
  onRefresh,
  onRunReconciliation,
}) => {
  const [mode, setMode] = useState<ReconciliationModeType>('CAUSAL')
  const [windowSeconds, setWindowSeconds] = useState<string>('30')
  const [topK, setTopK] = useState<string>('5')
  const [asOfTimestamp, setAsOfTimestamp] = useState<string>('')
  const [forceRebuild, setForceRebuild] = useState(false)
  const [formError, setFormError] = useState<string | null>(null)

  const memUi = resolveMemoryHealthUi(memorySummary)
  const runHealth = status?.run_health || 'UNINITIALIZED'
  const staleness = status?.staleness_status

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!jobId || running) return
    setFormError(null)

    const parsedWindow = Number(windowSeconds)
    if (!Number.isFinite(parsedWindow) || parsedWindow <= 0 || parsedWindow > 600) {
      setFormError('Short-term window must be between 0.1 and 600 seconds.')
      return
    }
    const parsedTopK = Number(topK)
    if (!Number.isInteger(parsedTopK) || parsedTopK < 1 || parsedTopK > 25) {
      setFormError('Top-K candidates must be an integer between 1 and 25.')
      return
    }
    let parsedAsOf: number | null = null
    if (asOfTimestamp.trim() !== '') {
      const n = Number(asOfTimestamp)
      if (!Number.isFinite(n) || n < 0) {
        setFormError('as_of_timestamp must be a non-negative finite number (seconds).')
        return
      }
      parsedAsOf = n
    }

    await onRunReconciliation({
      reconciliation_mode: mode,
      as_of_timestamp: parsedAsOf,
      max_short_window_seconds: parsedWindow,
      top_k: parsedTopK,
      force_rebuild: forceRebuild,
    })
  }

  return (
    <div className="space-y-4">
      {/* Calibration & Shadow-Mode Integrity Bar */}
      <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-3.5 flex flex-wrap items-center justify-between gap-3 text-xs">
        <div className="flex flex-wrap items-center gap-2 text-slate-300">
          <ShieldCheck className="w-4 h-4 text-emerald-400 shrink-0" />
          <span className="font-semibold text-white">Shadow-Mode Candidate Engine:</span>
          <span>MatchCalibrator:</span>
          <StatusBadge status={status?.calibration_status || 'NOT_CALIBRATED'} />
          <span className="text-slate-500">•</span>
          <span>Auto-Confirm:</span>
          <strong className="text-slate-200 font-mono">FALSE</strong>
          <span className="text-slate-500">•</span>
          <span className="text-slate-400">
            Cosine similarities rank uncalibrated candidates only; human decisions control canonical player identity.
          </span>
        </div>
        <button
          type="button"
          onClick={onRefresh}
          disabled={loadingStatus || running}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-700 hover:border-slate-600 bg-slate-950 text-slate-200 font-medium disabled:opacity-50"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loadingStatus ? 'animate-spin' : ''}`} />
          Refresh Status
        </button>
      </div>

      {/* Main Overview + Run Controls Split */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        {/* AREA A & 7: Overview + Read-Only Memory Summary */}
        <section className="xl:col-span-7 bg-slate-900/60 border border-slate-800 rounded-xl p-4 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
            <div>
              <h2 className="text-sm font-semibold text-white">Match, Job & Reconciliation Overview</h2>
              <p className="text-xs text-slate-400 mt-0.5">
                {matchName} (<span className="font-mono text-slate-300">{matchId}</span>)
              </p>
            </div>
            <div className="flex items-center gap-2">
              {completedJobs.length > 0 ? (
                <label className="text-xs text-slate-400 flex items-center gap-2">
                  <span>Job:</span>
                  <select
                    aria-label="Select processing job"
                    value={jobId || ''}
                    onChange={(e) => onSelectJob(e.target.value)}
                    className="px-2.5 py-1.5 bg-slate-950 border border-slate-800 rounded-lg text-xs text-white font-mono"
                  >
                    {completedJobs.map((j) => (
                      <option key={j.job_id} value={j.job_id}>
                        {j.job_id} ({j.pipeline_id})
                      </option>
                    ))}
                  </select>
                </label>
              ) : (
                <span className="text-xs text-amber-300">No completed CV job available</span>
              )}
            </div>
          </div>

          {/* Reconciliation Run Status Row */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5">
              <div className="text-[11px] text-slate-400">Run Health</div>
              <div className="mt-1">
                <StatusBadge status={runHealth} />
              </div>
              {staleness && staleness !== 'CURRENT' && (
                <div className="text-[11px] text-amber-300 mt-1">Staleness: {staleness}</div>
              )}
            </div>
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5">
              <div className="text-[11px] text-slate-400">Active Run & Mode</div>
              <div className="font-mono text-white truncate mt-1" title={status?.reconciliation_run_id || ''}>
                {status?.reconciliation_run_id || 'Uninitialized'}
              </div>
              <div className="text-[11px] text-slate-400 mt-0.5">
                Mode: <strong className="text-slate-200">{status?.reconciliation_mode || '—'}</strong>
              </div>
            </div>
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5 tabular-nums">
              <div className="text-[11px] text-slate-400">Candidates / Exclusions</div>
              <div className="text-sm font-bold text-white mt-1">
                {status?.initialized ? `${status.candidate_count} / ${status.excluded_candidate_count}` : '0 / 0'}
              </div>
              <div className="text-[11px] text-slate-400">Conflicts: {status?.conflict_count ?? 0}</div>
            </div>
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5 tabular-nums">
              <div className="text-[11px] text-slate-400">Memory Revision</div>
              <div className="font-mono text-[11px] text-slate-200 truncate mt-1" title={memorySummary?.memory_revision || ''}>
                {memorySummary?.memory_revision ? memorySummary.memory_revision.slice(0, 14) : '—'}
              </div>
              <div className="text-[11px] text-slate-400 mt-0.5">
                {status?.last_updated ? new Date(status.last_updated).toLocaleTimeString() : 'Not run yet'}
              </div>
            </div>
          </div>

          {/* Stale / Corrupt Reconciliation Warnings */}
          {status?.warnings && status.warnings.length > 0 && (
            <div
              className={`rounded-lg border p-3 text-xs flex items-start gap-2 ${
                runHealth === 'CORRUPT'
                  ? 'bg-rose-950/40 border-rose-700/60 text-rose-200'
                  : 'bg-amber-950/30 border-amber-700/50 text-amber-200'
              }`}
            >
              {runHealth === 'CORRUPT' ? (
                <ShieldAlert className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
              ) : (
                <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
              )}
              <div className="space-y-1">
                <div className="font-semibold">
                  {runHealth === 'CORRUPT'
                    ? 'Corrupt Reconciliation Run Detected'
                    : staleness === 'STALE'
                    ? 'Reconciliation Run Is Stale'
                    : 'Reconciliation Notice'}
                </div>
                <p>{status.warnings.join(' ')}</p>
              </div>
            </div>
          )}

          {/* Read-Only Prompt 04 Identity Memory Summary */}
          <div className="bg-slate-950/70 border border-slate-800 rounded-xl p-3.5 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Database className="w-4 h-4 text-sky-400" />
                <span className="text-xs font-semibold text-white">Identity Memory Summary (Read-Only)</span>
              </div>
              <StatusBadge status={memUi.health} />
            </div>

            <p className="text-[11px] text-slate-400">{memUi.guidance}</p>

            {memorySummary?.initialized && (
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2 text-[11px] tabular-nums">
                <div className="bg-slate-900/70 rounded p-2 border border-slate-800/80">
                  <div className="text-slate-400">Confirmed Players</div>
                  <div className="text-sm font-bold text-white">{memorySummary.confirmed_player_count ?? 0}</div>
                </div>
                <div className="bg-slate-900/70 rounded p-2 border border-slate-800/80">
                  <div className="text-slate-400">Prototypes</div>
                  <div className="text-sm font-bold text-emerald-300">{memorySummary.confirmed_prototype_count ?? 0}</div>
                </div>
                <div className="bg-slate-900/70 rounded p-2 border border-slate-800/80">
                  <div className="text-slate-400">Static Refs</div>
                  <div className="text-sm font-bold text-sky-300">{memorySummary.static_reference_count ?? 0}</div>
                </div>
                <div className="bg-slate-900/70 rounded p-2 border border-slate-800/80">
                  <div className="text-slate-400">Rolling Cache</div>
                  <div className="text-sm font-bold text-white">{memorySummary.short_term_entry_count ?? 0}</div>
                </div>
                <div className="bg-slate-900/70 rounded p-2 border border-slate-800/80">
                  <div className="text-slate-400">Quarantined</div>
                  <div className="text-sm font-bold text-amber-300">{memorySummary.quarantined_count ?? 0}</div>
                </div>
                <div className="bg-slate-900/70 rounded p-2 border border-slate-800/80">
                  <div className="text-slate-400">Cannot-Link</div>
                  <div className="text-sm font-bold text-rose-300">{memorySummary.cannot_link_count ?? 0}</div>
                </div>
              </div>
            )}

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-[11px] text-slate-400 pt-1 border-t border-slate-800/70">
              <div>
                <strong className="text-slate-300">Rolling Memory:</strong> Temporary{' '}
                {memorySummary?.short_term_window_seconds ?? 30}s window holding recent anonymous tracklet observations.
              </div>
              <div>
                <strong className="text-slate-300">Confirmed Gallery:</strong> Persistent human-verified player prototypes that outlive cache expiry.
              </div>
              <div>
                <strong className="text-slate-300">Quarantine:</strong> Low-quality, synthetic, flagged, or outlier samples excluded from matching.
              </div>
              <div>
                <strong className="text-slate-300">Cannot-Link Memory:</strong> Operator rejections preserved so blocked pairs are not re-proposed silently.
              </div>
            </div>
          </div>
        </section>

        {/* AREA B: Explicit Reconciliation Controls */}
        <section className="xl:col-span-5 bg-slate-900/60 border border-slate-800 rounded-xl p-4 flex flex-col justify-between space-y-4">
          <form onSubmit={handleSubmit} className="space-y-3.5">
            <div className="border-b border-slate-800 pb-2.5">
              <h2 className="text-sm font-semibold text-white">Shadow-Mode Reconciliation Controls</h2>
              <p className="text-xs text-slate-400 mt-0.5">
                Trigger candidate generation explicitly. Filters and navigation never launch runs automatically.
              </p>
            </div>

            <div className="space-y-2">
              <label className="block text-xs font-medium text-slate-300">Reconciliation Evaluation Mode</label>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => setMode('CAUSAL')}
                  className={`text-left p-2.5 rounded-lg border text-xs transition-colors ${
                    mode === 'CAUSAL'
                      ? 'bg-indigo-950/60 border-indigo-500/60 text-white'
                      : 'bg-slate-950/70 border-slate-800 text-slate-300 hover:border-slate-700'
                  }`}
                >
                  <div className="font-semibold flex items-center justify-between">
                    <span>CAUSAL (Default)</span>
                    {mode === 'CAUSAL' && <span className="text-[10px] text-indigo-300 font-mono">ACTIVE</span>}
                  </div>
                  <p className="text-[11px] text-slate-400 mt-1">
                    Restricts retrieval to evidence up to the query tracklet start time (no future leakage).
                  </p>
                </button>

                <button
                  type="button"
                  onClick={() => setMode('RETROSPECTIVE')}
                  className={`text-left p-2.5 rounded-lg border text-xs transition-colors ${
                    mode === 'RETROSPECTIVE'
                      ? 'bg-amber-950/50 border-amber-500/60 text-white'
                      : 'bg-slate-950/70 border-slate-800 text-slate-300 hover:border-slate-700'
                  }`}
                >
                  <div className="font-semibold flex items-center justify-between">
                    <span>RETROSPECTIVE</span>
                    {mode === 'RETROSPECTIVE' && <span className="text-[10px] text-amber-300 font-mono">ACTIVE</span>}
                  </div>
                  <p className="text-[11px] text-slate-400 mt-1">
                    Completed-match analysis that may inspect later match sightings (not live causal operation).
                  </p>
                </button>
              </div>
            </div>

            {mode === 'RETROSPECTIVE' && (
              <div className="bg-amber-500/10 border border-amber-500/30 rounded-lg p-2.5 text-[11px] text-amber-200 flex items-start gap-2">
                <Info className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
                <span>
                  Completed-match mode: candidates may use evidence after a query tracklet appears and are explicitly tagged RETROSPECTIVE.
                </span>
              </div>
            )}

            <div className="grid grid-cols-3 gap-2.5">
              <label className="block text-[11px] text-slate-400">
                Short Window (s)
                <input
                  type="number"
                  step="1"
                  min="1"
                  max="600"
                  value={windowSeconds}
                  onChange={(e) => setWindowSeconds(e.target.value)}
                  className="mt-1 w-full px-2.5 py-1.5 bg-slate-950 border border-slate-800 rounded-lg text-xs text-white tabular-nums"
                />
              </label>
              <label className="block text-[11px] text-slate-400">
                Top-K / Tracklet
                <input
                  type="number"
                  step="1"
                  min="1"
                  max="25"
                  value={topK}
                  onChange={(e) => setTopK(e.target.value)}
                  className="mt-1 w-full px-2.5 py-1.5 bg-slate-950 border border-slate-800 rounded-lg text-xs text-white tabular-nums"
                />
              </label>
              <label className="block text-[11px] text-slate-400">
                As-Of Time (s)
                <input
                  type="number"
                  step="0.1"
                  min="0"
                  placeholder="optional"
                  value={asOfTimestamp}
                  onChange={(e) => setAsOfTimestamp(e.target.value)}
                  className="mt-1 w-full px-2.5 py-1.5 bg-slate-950 border border-slate-800 rounded-lg text-xs text-white tabular-nums placeholder:text-slate-600"
                />
              </label>
            </div>

            <label className="inline-flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={forceRebuild}
                onChange={(e) => setForceRebuild(e.target.checked)}
                className="accent-emerald-500"
              />
              Force fresh run instead of reusing identical idempotent cache
            </label>

            {formError && (
              <div className="bg-rose-500/10 border border-rose-500/30 rounded-lg px-3 py-2 text-xs text-rose-300">
                {formError}
              </div>
            )}

            <button
              type="submit"
              disabled={!jobId || running || memUi.health !== 'READY'}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold text-xs disabled:opacity-45 transition-colors"
            >
              {running ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Running Shadow Reconciliation...
                </>
              ) : (
                <>
                  <Play className="w-4 h-4" />
                  Run Shadow Reconciliation ({mode})
                </>
              )}
            </button>
            {memUi.health !== 'READY' && (
              <p className="text-[11px] text-amber-300">
                Run disabled while memory status is <span className="font-mono">{memUi.health}</span>. Refresh/generate tracklet evidence first.
              </p>
            )}
          </form>
        </section>
      </div>
    </div>
  )
}

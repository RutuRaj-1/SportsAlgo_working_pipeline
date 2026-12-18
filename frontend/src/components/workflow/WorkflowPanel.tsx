// Phase 9A: automated workflow (Phase 8B) — start / resume / reuse, real stage status, retry and cancel.
import React, { useCallback, useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { ChevronDown, ChevronRight, Play, RotateCcw, Square, Workflow } from 'lucide-react'
import {
  ApiError,
  cancelWorkflow,
  fetchMatchWorkflows,
  fetchWorkflowPreflight,
  fetchWorkflowStatusSignal,
  retryWorkflow,
  startWorkflow,
} from '../../services/api'
import type { ProcessingJob, WorkflowStatusView } from '../../types'
import {
  buildWorkflowRequest,
  DEFAULT_WORKFLOW_FORM,
  GROUPING_PROFILES,
  isWorkflowTerminal,
  PROCESSING_PROFILES,
  recallActiveWorkflow,
  rememberActiveWorkflow,
  selectWorkflowToShow,
  workflowActions,
  workflowElapsedSeconds,
  workflowStages,
  type StageDisplayStatus,
  type WorkflowFormState,
} from '../../lib/workflowState'
import { browserStorage } from '../../lib/reviewerName'
import { usePolling } from '../../hooks/usePolling'
import { buttonCls, Dialog, ErrorState, IdCode, LoadingState, Notice, Panel, Tone } from '../common/ui'
import { cn, formatDurationSeconds, formatIsoTimestamp } from '../../lib/utils'

const STAGE_TONE: Record<StageDisplayStatus, string> = {
  NOT_STARTED: 'slate', WAITING: 'slate', QUEUED: 'amber', RUNNING: 'sky', COMPLETED: 'emerald', REUSED: 'emerald',
  FAILED: 'rose', INTERRUPTED: 'rose', STALE: 'amber', CANCELLED: 'slate',
}

interface Props {
  matchId: string
  completedCvJobs: ProcessingJob[]
  hasSourceVideo: boolean
  onWorkflowFinished?: (wf: WorkflowStatusView) => void
}

export const WorkflowPanel: React.FC<Props> = ({ matchId, completedCvJobs, hasSourceVideo, onWorkflowFinished }) => {
  const [form, setForm] = useState<WorkflowFormState>(() => ({
    ...DEFAULT_WORKFLOW_FORM,
    sourceJobId: completedCvJobs[0]?.job_id ?? null,
  }))
  const [advancedOpen, setAdvancedOpen] = useState(false)
  const [workflows, setWorkflows] = useState<WorkflowStatusView[] | null>(null)
  const [listError, setListError] = useState<string | null>(null)
  const [watchedId, setWatchedId] = useState<string | null>(null)
  const [snapshot, setSnapshot] = useState<WorkflowStatusView | null>(null)
  const [busy, setBusy] = useState<null | 'start' | 'retry' | 'cancel' | 'preflight'>(null)
  const [actionError, setActionError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [preflight, setPreflight] = useState<Record<string, any> | null>(null)
  const [confirmCancel, setConfirmCancel] = useState(false)
  const [now, setNow] = useState(() => new Date().toISOString())

  useEffect(() => {
    setForm((f) => (f.sourceJobId || !completedCvJobs[0] ? f : { ...f, sourceJobId: completedCvJobs[0].job_id }))
  }, [completedCvJobs])

  const loadList = useCallback(async () => {
    try {
      setListError(null)
      const res = await fetchMatchWorkflows(matchId)
      setWorkflows(res.workflows)
      return res.workflows
    } catch (err) {
      setListError(err instanceof Error ? err.message : String(err))
      setWorkflows([])
      return []
    }
  }, [matchId])

  // Restore the watched workflow after a refresh (backend state is the truth; storage only remembers which one).
  useEffect(() => {
    let alive = true
    setWorkflows(null)
    setSnapshot(null)
    setWatchedId(null)
    loadList().then((list) => {
      if (!alive) return
      const chosen = selectWorkflowToShow(list, recallActiveWorkflow(browserStorage(), matchId))
      setWatchedId(chosen?.workflow_id ?? null)
      setSnapshot(chosen)
    })
    return () => { alive = false }
  }, [matchId, loadList])

  const shouldPoll = Boolean(watchedId && snapshot && !isWorkflowTerminal(snapshot.status))
  const polled = usePolling<WorkflowStatusView>(
    shouldPoll ? `${matchId}:${watchedId}` : null,
    (signal) => fetchWorkflowStatusSignal(matchId, watchedId as string, signal),
    (wf) => isWorkflowTerminal(wf.status),
    2500
  )
  const current = polled.data && polled.data.workflow_id === watchedId ? polled.data : snapshot

  useEffect(() => {
    if (polled.data && polled.data.workflow_id === watchedId && isWorkflowTerminal(polled.data.status)) {
      setSnapshot(polled.data)
      onWorkflowFinished?.(polled.data)
      void loadList()
    }
  }, [polled.data, watchedId])

  useEffect(() => {
    if (!current || isWorkflowTerminal(current.status)) return
    const t = window.setInterval(() => setNow(new Date().toISOString()), 1000)
    return () => window.clearInterval(t)
  }, [current?.status])

  const watch = (wf: WorkflowStatusView) => {
    setWatchedId(wf.workflow_id)
    setSnapshot(wf)
    rememberActiveWorkflow(browserStorage(), matchId, wf.workflow_id)
  }

  const runPreflight = async () => {
    setBusy('preflight')
    setActionError(null)
    try {
      setPreflight(await fetchWorkflowPreflight(matchId, { sourceJobId: form.sourceJobId, processingProfile: form.processingProfile }))
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(null)
    }
  }

  const start = async () => {
    setBusy('start')
    setActionError(null)
    setNotice(null)
    try {
      const res = await startWorkflow(matchId, buildWorkflowRequest(form))
      watch(res)
      setNotice({
        CREATED: 'Workflow started.',
        DEDUPLICATED: 'An identical workflow is already running; now following it.',
        RESUMED: 'The previous identical workflow failed; it was resumed from its failed stage.',
        REUSED_COMPLETED: 'An identical completed workflow with current outputs exists; nothing was re-run.',
      }[res.outcome] || res.outcome)
      void loadList()
    } catch (err) {
      if (err instanceof ApiError && err.code === 'WORKFLOW_PREFLIGHT_BLOCKED') {
        setPreflight(err.body?.preflight ?? null)
        setActionError('Preflight blocked the workflow; see the checks below.')
      } else {
        setActionError(err instanceof Error ? err.message : String(err))
      }
    } finally {
      setBusy(null)
    }
  }

  const doRetry = async () => {
    if (!current) return
    setBusy('retry')
    setActionError(null)
    try {
      watch(await retryWorkflow(matchId, current.workflow_id))
      setNotice('Retry submitted: the workflow resumes from its failed stage and reuses completed stages.')
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(null)
    }
  }

  const doCancel = async () => {
    if (!current) return
    setBusy('cancel')
    setActionError(null)
    try {
      const res = await cancelWorkflow(matchId, current.workflow_id)
      setSnapshot(res)
      setWatchedId(res.workflow_id)
      setNotice('Workflow orchestration cancelled. Child jobs already running are not killed; their results are not consumed. You can retry later.')
      void loadList()
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(null)
      setConfirmCancel(false)
    }
  }

  const stages = useMemo(() => (current ? workflowStages(current, now) : []), [current, now])
  const actions = workflowActions(current)
  const freshCvPossible = hasSourceVideo
  const canStart = form.sourceJobId ? true : freshCvPossible

  return (
    <Panel
      title={<span className="flex items-center gap-2"><Workflow className="w-4 h-4 text-rose-400" />Automated identity workflow</span>}
      subtitle="One request runs CV (if needed), evidence, media clock, memory, reconciliation, machine grouping and an optional preview video. Nothing is confirmed automatically."
    >
      <div className="grid grid-cols-1 xl:grid-cols-5 gap-4">
        {/* Configuration */}
        <div className="xl:col-span-2 space-y-3">
          <fieldset className="space-y-1.5">
            <legend className="text-[11px] font-semibold text-slate-300 mb-1">Source</legend>
            <label className="flex items-center gap-2 text-xs text-slate-300">
              <input type="radio" name="wf-source" checked={Boolean(form.sourceJobId)} disabled={!completedCvJobs.length}
                onChange={() => setForm({ ...form, sourceJobId: completedCvJobs[0]?.job_id ?? null })} />
              Reuse a completed CV job
            </label>
            {form.sourceJobId && (
              <select aria-label="Completed CV job" value={form.sourceJobId}
                onChange={(e) => setForm({ ...form, sourceJobId: e.target.value })}
                className="ml-6 w-[calc(100%-1.5rem)] px-2 py-1.5 rounded-md bg-slate-950 border border-slate-700 text-xs text-white">
                {completedCvJobs.map((j) => (
                  <option key={j.job_id} value={j.job_id}>{j.job_id} · {j.pipeline_id} · {formatIsoTimestamp(j.completed_at || (j as { created_at?: string }).created_at)}</option>
                ))}
              </select>
            )}
            <label className="flex items-center gap-2 text-xs text-slate-300">
              <input type="radio" name="wf-source" checked={!form.sourceJobId} disabled={!freshCvPossible}
                onChange={() => setForm({ ...form, sourceJobId: null })} />
              Process the uploaded video (new CV run)
              {!freshCvPossible && <span className="text-slate-500">— upload a video first</span>}
            </label>
          </fieldset>

          <fieldset className="space-y-1.5">
            <legend className="text-[11px] font-semibold text-slate-300 mb-1">Identity processing profile</legend>
            {PROCESSING_PROFILES.map((p) => (
              <label key={p.id} className={cn('flex items-start gap-2 rounded-md border px-2 py-1.5 text-xs cursor-pointer',
                form.processingProfile === p.id ? 'border-rose-700 bg-rose-950/20' : 'border-slate-800 hover:border-slate-700')}>
                <input type="radio" name="wf-profile" className="mt-0.5" checked={form.processingProfile === p.id}
                  onChange={() => setForm({ ...form, processingProfile: p.id })} />
                <span>
                  <span className="text-slate-100 font-medium">{p.label}</span>
                  {p.experimental && <Tone tone="amber" className="ml-1.5">experimental</Tone>}
                  <span className="block text-[11px] text-slate-400">{p.description}</span>
                </span>
              </label>
            ))}
          </fieldset>

          {form.processingProfile !== 'RAW_TRACKING' && (
            <fieldset className="space-y-1">
              <legend className="text-[11px] font-semibold text-slate-300 mb-1">Grouping thresholds</legend>
              <div className="flex flex-wrap gap-2">
                {GROUPING_PROFILES.map((g) => (
                  <label key={g.id} className="flex items-center gap-1.5 text-xs text-slate-300" title={g.description}>
                    <input type="radio" name="wf-grouping" checked={form.groupingProfile === g.id}
                      onChange={() => setForm({ ...form, groupingProfile: g.id })} />
                    {g.label}
                  </label>
                ))}
              </div>
              <p className="text-[11px] text-slate-500">
                Recent retrieval covers genuine gaps up to 30 s. Historical retrieval (experimental profile only) also
                considers 30–300 s gaps; more proposed associations can mean more false merges to reject.
              </p>
            </fieldset>
          )}

          <div>
            <button type="button" className={buttonCls.ghost} onClick={() => setAdvancedOpen(!advancedOpen)} aria-expanded={advancedOpen}>
              {advancedOpen ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />} Advanced (preview video)
            </button>
            {advancedOpen && (
              <div className="mt-2 space-y-2 pl-4 text-xs text-slate-300">
                <label className="flex items-center gap-2">
                  <input type="checkbox" checked={form.renderEnabled} onChange={(e) => setForm({ ...form, renderEnabled: e.target.checked })} />
                  Render an annotated preview video (CPU, about 2.7× video length)
                </label>
                {form.renderEnabled && (
                  <label className="flex items-center gap-2">Scale
                    <select value={form.renderScale} onChange={(e) => setForm({ ...form, renderScale: Number(e.target.value) })}
                      className="px-2 py-1 rounded bg-slate-950 border border-slate-700">
                      {[1, 0.75, 0.5].map((s) => <option key={s} value={s}>{s}×</option>)}
                    </select>
                  </label>
                )}
              </div>
            )}
          </div>

          <div className="flex flex-wrap gap-2">
            <button type="button" className={buttonCls.primary} disabled={!canStart || busy !== null} onClick={start}>
              <Play className="w-3.5 h-3.5" />{busy === 'start' ? 'Starting…' : 'Start workflow'}
            </button>
            <button type="button" className={buttonCls.secondary} disabled={busy !== null} onClick={runPreflight}>
              {busy === 'preflight' ? 'Checking…' : 'Check readiness'}
            </button>
          </div>
          {preflight && (
            <div className="rounded-md border border-slate-800 bg-slate-950/40 p-2 text-[11px] space-y-1">
              <div className="flex items-center gap-2">Preflight <Tone tone={preflight.status === 'READY' ? 'emerald' : 'rose'}>{preflight.status}</Tone></div>
              {(preflight.checks || []).filter((c: any) => c.status !== 'OK').map((c: any) => (
                <div key={c.check} className="text-amber-200">{c.check}: {c.code || c.status}</div>
              ))}
            </div>
          )}
          {actionError && <ErrorState message={actionError} />}
          {notice && <Notice>{notice}</Notice>}
        </div>

        {/* Status */}
        <div className="xl:col-span-3 space-y-3">
          {workflows === null ? <LoadingState label="Loading workflows…" /> : listError ? (
            <ErrorState message={listError} onRetry={() => void loadList()} />
          ) : !current ? (
            <Notice>No workflow has been run for this match yet.</Notice>
          ) : (
            <>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="space-y-0.5">
                  <div className="flex items-center gap-2 text-xs text-slate-300">
                    <IdCode id={current.workflow_id} keep={14} />
                    <Tone tone={current.status === 'COMPLETED' ? 'emerald' : current.status === 'RUNNING' ? 'sky' : current.status === 'CANCELLED' ? 'slate' : 'rose'}>{current.status}</Tone>
                    {current.status === 'COMPLETED' && (
                      <Tone tone={current.outputs_freshness === 'CURRENT' ? 'emerald' : 'amber'}>outputs {current.outputs_freshness}</Tone>
                    )}
                  </div>
                  <div className="text-[11px] text-slate-500">
                    {current.processing_profile} · source {current.source_job_id || 'new CV run'} · elapsed {formatDurationSeconds(workflowElapsedSeconds(current, now))}
                    {polled.consecutiveFailures > 0 && <span className="text-amber-300"> · status poll failing ({polled.consecutiveFailures}×), retrying</span>}
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  {workflows.length > 1 && (
                    <select aria-label="Workflow history" value={current.workflow_id}
                      onChange={(e) => { const wf = workflows.find((w) => w.workflow_id === e.target.value); if (wf) watch(wf) }}
                      className="px-2 py-1 rounded bg-slate-950 border border-slate-700 text-[11px] text-slate-200">
                      {[...workflows].reverse().map((w) => <option key={w.workflow_id} value={w.workflow_id}>{w.workflow_id} · {w.status}</option>)}
                    </select>
                  )}
                  {actions.canRetry && (
                    <button type="button" className={buttonCls.secondary} disabled={busy !== null} onClick={doRetry}>
                      <RotateCcw className="w-3.5 h-3.5" />{busy === 'retry' ? 'Retrying…' : 'Retry from failed stage'}
                    </button>
                  )}
                  {actions.canCancel && (
                    <button type="button" className={buttonCls.danger} disabled={busy !== null} onClick={() => setConfirmCancel(true)}>
                      <Square className="w-3.5 h-3.5" />Cancel
                    </button>
                  )}
                </div>
              </div>

              {current.failure && (
                <Notice tone={current.status === 'CANCELLED' ? 'info' : 'error'}>
                  <strong>{current.failure.code}</strong> at {String((current.failure as any).stage || '')}: {current.failure.message || ''}
                  {actions.retryReason && <div className="mt-1 text-amber-200">Retry unavailable: {actions.retryReason}</div>}
                </Notice>
              )}

              <ol className="space-y-1" aria-label="Workflow stages">
                {stages.map((s) => (
                  <li key={s.stage} className="rounded-md border border-slate-800 bg-slate-950/30 px-2.5 py-1.5">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                      <span className="text-slate-200 font-medium" title={s.description}>{s.label}</span>
                      <span className="flex items-center gap-2 text-[11px] text-slate-400">
                        {s.elapsedSeconds !== null && <span>{formatDurationSeconds(s.elapsedSeconds)}</span>}
                        <Tone tone={STAGE_TONE[s.status]}>{s.status.replace('_', ' ').toLowerCase()}</Tone>
                      </span>
                    </div>
                    {(s.status === 'RUNNING' || s.status === 'QUEUED') && (
                      <div className="mt-1.5">
                        <div className="h-1.5 w-full rounded bg-slate-800 overflow-hidden" role="progressbar"
                          aria-label={`${s.label} progress`} aria-valuemin={0} aria-valuemax={100}
                          aria-valuenow={s.indeterminate ? undefined : s.progressPct ?? undefined}>
                          {s.indeterminate
                            ? <div className="h-full w-1/3 bg-sky-500/70 animate-pulse" />
                            : <div className="h-full bg-sky-500" style={{ width: `${s.progressPct}%` }} />}
                        </div>
                        <div className="text-[11px] text-slate-500 mt-0.5">
                          {s.indeterminate ? 'Progress not reported by the backend' : `${s.progressPct}% (backend-reported)`}
                          {s.detail ? ` · ${s.detail}` : ''}
                        </div>
                      </div>
                    )}
                    {(s.status === 'COMPLETED' || s.status === 'REUSED' || s.status === 'STALE') && s.detail && (
                      <div className="text-[11px] text-slate-500 mt-0.5">{s.detail}</div>
                    )}
                  </li>
                ))}
              </ol>

              {current.status === 'COMPLETED' && (
                <div className="flex flex-wrap gap-2 text-xs">
                  {current.outputs?.proposal_run_id && (
                    <Link className={buttonCls.secondary} to={`/matches/${matchId}/review?job=${current.source_job_id || ''}&run=${current.outputs.proposal_run_id}`}>
                      Review proposals
                    </Link>
                  )}
                  <Link className={buttonCls.secondary} to={`/matches/${matchId}/analysis?job=${current.source_job_id || ''}`}>Open analysis</Link>
                  {current.outputs?.render_id && (
                    <Link className={buttonCls.secondary} to={`/matches/${matchId}/videos?job=${current.source_job_id || ''}`}>Open videos</Link>
                  )}
                </div>
              )}
            </>
          )}
        </div>
      </div>

      <Dialog open={confirmCancel} title="Cancel workflow orchestration?" onClose={() => setConfirmCancel(false)}
        footer={<>
          <button type="button" className={buttonCls.secondary} onClick={() => setConfirmCancel(false)}>Keep running</button>
          <button type="button" className={buttonCls.danger} onClick={doCancel} disabled={busy === 'cancel'}>Cancel workflow</button>
        </>}>
        <p>The workflow stops advancing. A child job that is already running is not killed (it may be shared with another workflow); its result is simply not consumed. A cancelled workflow can be retried later.</p>
      </Dialog>
    </Panel>
  )
}

// frontend/src/pages/InputAnalysisPage.tsx
import React, { useCallback, useEffect, useMemo, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  ClipboardList,
  Clock,
  FileWarning,
  Film,
  History,
  Image as ImageIcon,
  Info,
  Loader2,
  Play,
  RefreshCw,
  Save,
  ScanSearch,
  ShieldAlert,
  Sparkles,
  X,
  ZoomIn,
} from 'lucide-react'
import {
  fetchInputAnalysisOverview,
  fetchInputAnalysisRun,
  fetchMatch,
  fetchOperatorKnowledge,
  getPreprocessingAssetUrl,
  triggerInputAnalysis,
  updateOperatorKnowledge,
} from '@/services/api'
import { useMatchStore } from '@/store/useMatchStore'
import { StatusBadge } from '@/components/ui/StatusBadge'
import { cn, formatDurationSeconds, formatIsoTimestamp } from '@/lib/utils'
import type {
  InputAnalysisBundle,
  InputAnalysisJob,
  InputAnalysisRunSummary,
  Match,
  OperatorKnowledge,
} from '@/types'

const GROUP_LABELS: Record<string, string> = {
  team_a: 'Team A Group References',
  team_b: 'Team B Group References',
  kits: 'Jersey & Kit References',
  bibs: 'Training Bib References',
  players: 'Individual Player References',
  other: 'Other References',
}

export const InputAnalysisPage: React.FC = () => {
  const { matchId: routeMatchId } = useParams<{ matchId: string }>()
  const { activeMatchId, setActiveMatch } = useMatchStore()
  const matchId = routeMatchId || activeMatchId

  const [match, setMatch] = useState<Match | null>(null)
  const [knowledge, setKnowledge] = useState<OperatorKnowledge | null>(null)
  const [notesDraft, setNotesDraft] = useState('')
  const [savingNotes, setSavingNotes] = useState(false)

  const [activeBundle, setActiveBundle] = useState<InputAnalysisBundle | null>(null)
  const [runs, setRuns] = useState<InputAnalysisRunSummary[]>([])
  const [jobs, setJobs] = useState<InputAnalysisJob[]>([])

  const [loading, setLoading] = useState(true)
  const [triggering, setTriggering] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  const [selectedRefGroup, setSelectedRefGroup] = useState<string>('all')
  const [sampledModalOpen, setSampledModalOpen] = useState(false)
  const [warningsModalOpen, setWarningsModalOpen] = useState(false)

  const loadAll = useCallback(async () => {
    if (!matchId) {
      setLoading(false)
      return
    }
    try {
      setError(null)
      const [matchRes, overviewRes, knowRes] = await Promise.all([
        fetchMatch(matchId),
        fetchInputAnalysisOverview(matchId),
        fetchOperatorKnowledge(matchId).catch(() => null),
      ])
      setMatch(matchRes)
      setActiveMatch(matchRes)
      setRuns(overviewRes.runs || [])
      setJobs(overviewRes.jobs || [])
      if (overviewRes.latest) {
        setActiveBundle((prev) => {
          if (
            prev &&
            prev.analysis_id !== overviewRes.latest?.analysis_id &&
            overviewRes.runs.some((r) => r.analysis_id === prev.analysis_id)
          ) {
            return prev
          }
          return overviewRes.latest
        })
      } else {
        setActiveBundle(null)
      }
      if (knowRes) {
        setKnowledge(knowRes)
        setNotesDraft((prev) => (prev === '' ? knowRes.operator_notes || '' : prev))
      }
    } catch (err: any) {
      setError(err?.message || 'Failed to inspect match input intelligence.')
    } finally {
      setLoading(false)
    }
  }, [matchId, setActiveMatch])

  useEffect(() => {
    loadAll()
  }, [loadAll])

  const latestJob = jobs[0] || null
  const isJobRunning = Boolean(
    latestJob && (latestJob.status === 'queued' || latestJob.status === 'running')
  )

  // Real polling while bounded background executor runs input inspection
  useEffect(() => {
    if (!isJobRunning || !matchId) return
    const timer = window.setInterval(() => {
      loadAll()
    }, 1500)
    return () => window.clearInterval(timer)
  }, [isJobRunning, matchId, loadAll])

  const handleAnalyze = async () => {
    if (!matchId) return
    try {
      setTriggering(true)
      setError(null)
      setNotice(null)
      const res = await triggerInputAnalysis(matchId, { max_sampled_frames: 8 })
      setNotice(res.message)
      setActiveBundle(null)
      await loadAll()
    } catch (err: any) {
      setError(err?.message || 'Failed to trigger input analysis.')
    } finally {
      setTriggering(false)
    }
  }

  const handleSelectRun = async (analysisId: string) => {
    if (!matchId) return
    try {
      setError(null)
      const run = await fetchInputAnalysisRun(matchId, analysisId)
      setActiveBundle(run)
    } catch (err: any) {
      setError(err?.message || 'Failed to load previous analysis run.')
    }
  }

  const handleSaveNotes = async () => {
    if (!matchId) return
    try {
      setSavingNotes(true)
      setError(null)
      const updated = await updateOperatorKnowledge(matchId, { operator_notes: notesDraft })
      setKnowledge(updated)
      setNotice('Operator notes saved to operator_knowledge.json.')
      await loadAll()
    } catch (err: any) {
      setError(err?.message || 'Failed to update operator knowledge.')
    } finally {
      setSavingNotes(false)
    }
  }

  const filteredRefItems = useMemo(() => {
    const items = activeBundle?.reference_analysis?.items || []
    if (selectedRefGroup === 'all') return items
    return items.filter((item) => item.normalized_group === selectedRefGroup)
  }, [activeBundle, selectedRefGroup])

  if (!matchId) {
    return (
      <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-10 text-center max-w-xl mx-auto mt-8">
        <ScanSearch className="w-10 h-10 text-slate-500 mx-auto mb-3" />
        <h2 className="text-lg font-semibold text-white">No Match Selected</h2>
        <p className="text-sm text-slate-400 mt-1 mb-5">
          Select a match first to analyze uploaded video frames, references, and readiness.
        </p>
        <Link
          to="/matches"
          className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold text-sm"
        >
          Browse Matches
        </Link>
      </div>
    )
  }

  if (loading) {
    return (
      <div className="flex items-center justify-center py-20 text-slate-400 gap-2 text-sm">
        <Loader2 className="w-5 h-5 animate-spin text-emerald-400" />
        Loading match input intelligence workspace...
      </div>
    )
  }

  const readiness = activeBundle?.readiness
  const videoRes = activeBundle?.video_analysis
  const refRes = activeBundle?.reference_analysis
  const ctxRes = activeBundle?.context_analysis

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 text-xs text-slate-400 mb-1">
            <Link to={`/matches/${matchId}`} className="hover:text-slate-200">
              {match?.name || 'Match'}
            </Link>
            <span>/</span>
            <span className="text-emerald-400 font-medium">Input Intelligence & Readiness</span>
          </div>
          <h1 className="text-2xl font-bold text-white tracking-tight">
            Match Input Intelligence &amp; Pre-Processing
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Verify video decodability, inspect representative frames, inventory optional references, and check readiness before CV processing.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={() => loadAll()}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border border-slate-700 hover:border-slate-600 bg-slate-900 text-slate-200 text-xs font-medium"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            Refresh Status
          </button>

          <button
            type="button"
            disabled={triggering || isJobRunning}
            onClick={handleAnalyze}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold text-sm disabled:opacity-50"
          >
            {triggering || isJobRunning ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : (
              <Play className="w-4 h-4" />
            )}
            {activeBundle ? 'Re-Analyze Inputs' : 'Analyze Inputs'}
          </button>

          {readiness?.video_ready && (
            <Link
              to={`/matches/${matchId}/processing`}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-sky-500 hover:bg-sky-600 text-slate-950 font-semibold text-sm"
            >
              Proceed to Video Processing
              <ArrowRight className="w-4 h-4" />
            </Link>
          )}
        </div>
      </div>

      {/* Honest Scope Disclaimer */}
      <div className="bg-sky-500/10 border border-sky-500/30 rounded-xl p-4 flex items-start gap-3 text-xs text-sky-100/90">
        <Info className="w-4 h-4 text-sky-400 shrink-0 mt-0.5" />
        <span>
          <strong>Pre-Processing Scope:</strong> Input Intelligence verifies asset integrity,
          decodes sampled video frames, and organizes operator metadata. No player detection,
          Deep-EIoU tracking, jersey OCR, face recognition, or Re-ID comparison runs here.
        </span>
      </div>

      {error && (
        <div className="bg-rose-500/10 border border-rose-500/30 text-rose-300 text-sm px-4 py-3 rounded-lg">
          {error}
        </div>
      )}
      {notice && (
        <div className="bg-emerald-500/10 border border-emerald-500/30 text-emerald-300 text-sm px-4 py-3 rounded-lg flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 shrink-0" />
          <span>{notice}</span>
        </div>
      )}

      {/* Staleness Banner */}
      {activeBundle?.is_stale && (
        <div className="bg-amber-500/10 border border-amber-500/40 rounded-xl p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="flex items-start gap-3">
            <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
            <div className="text-xs text-amber-100 space-y-1">
              <div className="font-semibold text-amber-200">
                Analysis Run `{activeBundle.analysis_id}` is Marked Stale
              </div>
              <p>
                Match inputs changed since this analysis ran:{' '}
                {(activeBundle.stale_reasons || []).join('; ') || 'Input mismatch detected.'}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={handleAnalyze}
            disabled={triggering || isJobRunning}
            className="px-3.5 py-2 rounded-lg bg-amber-500 hover:bg-amber-400 text-slate-950 font-semibold text-xs shrink-0"
          >
            Re-Analyze Inputs
          </button>
        </div>
      )}

      {/* A. Match Context Panel & History Selector */}
      <section className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <div className="xl:col-span-2 bg-slate-900/60 border border-slate-800 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold text-white flex items-center gap-2">
              <ClipboardList className="w-4 h-4 text-emerald-400" />
              Match Context (Independent Attributes)
            </h2>
            {match && <StatusBadge status={match.status} />}
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
              <span className="text-slate-500 block">Match</span>
              <span className="text-white font-medium">{match?.name}</span>
            </div>
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
              <span className="text-slate-500 block">Teams</span>
              <span className="text-white font-medium">
                {match?.team_a} vs {match?.team_b}
              </span>
            </div>
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
              <span className="text-slate-500 block">Competition Format</span>
              <span className="text-slate-100 font-medium">{match?.competition_format}</span>
            </div>
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
              <span className="text-slate-500 block">Identification Condition</span>
              <span className="text-emerald-300 font-medium">
                {match?.identification_conditions}
              </span>
            </div>
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
              <span className="text-slate-500 block">Video Attached</span>
              <span className="text-slate-100 font-medium">
                {match?.video_uploaded ? match.video_filename : 'No video uploaded'}
              </span>
            </div>
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
              <span className="text-slate-500 block">Reference Photos</span>
              <span className="text-slate-100 font-medium tabular-nums">
                {match?.reference_images_count ?? 0} uploaded
              </span>
            </div>
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
              <span className="text-slate-500 block">Roster</span>
              <span className="text-slate-100 font-medium">
                {match?.roster_available ? 'Available' : 'Optional / None'}
              </span>
            </div>
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
              <span className="text-slate-500 block">Operator Notes</span>
              <span className="text-slate-100 font-medium">
                {knowledge?.operator_notes ? 'Provided' : 'Optional / Empty'}
              </span>
            </div>
          </div>

          {ctxRes?.condition_profile && (
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3.5 text-xs space-y-1.5">
              <div className="font-semibold text-white">{ctxRes.condition_profile.profile_title}</div>
              <p className="text-slate-300">{ctxRes.condition_profile.summary}</p>
              {ctxRes.condition_profile.guidance_notes.map((g, i) => (
                <div key={i} className="text-[11px] text-slate-400">
                  • {g}
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Bounded Job Execution & Previous Analysis Runs */}
        <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold text-white flex items-center gap-2">
              <History className="w-4 h-4 text-sky-400" />
              Analysis Runs &amp; Events
            </h2>
            {latestJob && <StatusBadge status={latestJob.status} />}
          </div>

          {latestJob && (
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3 space-y-2 text-xs">
              <div className="flex items-center justify-between">
                <span className="font-medium text-white">Latest Job: {latestJob.job_id}</span>
                <span className="text-slate-400 font-mono">
                  {latestJob.status === 'completed' ? '100%' : latestJob.status}
                </span>
              </div>
              <div className="text-slate-300">
                Stage: <strong className="text-emerald-300">{latestJob.current_stage}</strong>
              </div>
              {latestJob.error_message && (
                <div className="text-rose-300 bg-rose-500/10 border border-rose-500/30 rounded p-2">
                  {latestJob.error_message}
                </div>
              )}
              {latestJob.events && latestJob.events.length > 0 && (
                <div className="max-h-28 overflow-y-auto space-y-1 pt-1 border-t border-slate-800">
                  {latestJob.events.map((ev, i) => (
                    <div key={i} className="text-[11px] text-slate-400 font-mono truncate" title={ev.message}>
                      <span className="text-slate-500">[{ev.event_type}]</span> {ev.message}
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {runs.length > 0 ? (
            <div className="space-y-1.5">
              <label className="text-xs font-medium text-slate-300 block">
                View Previous Analysis ({runs.length})
              </label>
              <select
                value={activeBundle?.analysis_id || ''}
                onChange={(e) => handleSelectRun(e.target.value)}
                className="w-full px-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-xs text-white"
              >
                {runs.map((r) => (
                  <option key={r.analysis_id} value={r.analysis_id}>
                    {r.analysis_id} • {r.readiness_state}
                    {r.is_stale ? ' (Stale)' : ''} • {formatIsoTimestamp(r.created_at)}
                  </option>
                ))}
              </select>
            </div>
          ) : (
            <p className="text-xs text-slate-400">
              No previous input-analysis runs recorded for this match yet. Click{' '}
              <strong className="text-white">Analyze Inputs</strong> to run bounded pre-processing.
            </p>
          )}
        </div>
      </section>

      {/* D. Operator Knowledge Notes Editor */}
      <section className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 space-y-3">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-white">Operator Match Notes (Optional)</h2>
            <p className="text-xs text-slate-400">
              Persist freeform context (kit colors, keeper notes, camera angle, bib switches) in `knowledge/operator_knowledge.json`.
            </p>
          </div>
          <button
            type="button"
            disabled={savingNotes}
            onClick={handleSaveNotes}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg border border-emerald-500/40 bg-emerald-500/15 hover:bg-emerald-500/25 text-emerald-300 text-xs font-semibold shrink-0 disabled:opacity-50"
          >
            {savingNotes ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Save className="w-3.5 h-3.5" />}
            Save Operator Notes
          </button>
        </div>
        <textarea
          rows={2}
          value={notesDraft}
          onChange={(e) => setNotesDraft(e.target.value)}
          placeholder="Optional operator context (e.g. 'Second-half filming from East stand; goalkeeper wears neon green')..."
          className="w-full px-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-xs text-white placeholder:text-slate-600"
        />
        {ctxRes && ctxRes.missing_optional_information.length > 0 && (
          <div className="flex flex-wrap gap-1.5 text-[11px] text-slate-400">
            <span className="text-slate-500">Missing optional items (never blocking):</span>
            {ctxRes.missing_optional_information.map((m) => (
              <span key={m} className="px-2 py-0.5 rounded bg-slate-950 border border-slate-800">
                {m}
              </span>
            ))}
          </div>
        )}
      </section>

      {activeBundle ? (
        <>
          {/* E. Readiness Assessment Panel */}
          {readiness && (
            <section className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div className="flex items-center gap-3">
                  <Sparkles className="w-5 h-5 text-emerald-400" />
                  <div>
                    <h2 className="text-base font-semibold text-white">Input Readiness Assessment</h2>
                    <div className="text-xs text-slate-400 font-mono">{readiness.rule_id}</div>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <StatusBadge status={readiness.state} />
                  {(readiness.warnings.length > 0 || readiness.blocking_issues.length > 0) && (
                    <button
                      type="button"
                      onClick={() => setWarningsModalOpen(true)}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-700 hover:border-slate-600 text-xs text-slate-200"
                    >
                      <FileWarning className="w-3.5 h-3.5 text-amber-400" />
                      Review Warnings ({readiness.warnings.length + readiness.blocking_issues.length})
                    </button>
                  )}
                </div>
              </div>

              <p className="text-sm text-slate-200 leading-relaxed">{readiness.rule_explanation}</p>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
                <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
                  <span className="text-slate-500 block">Video Readiness</span>
                  <span
                    className={
                      readiness.video_ready ? 'text-emerald-400 font-semibold' : 'text-rose-400 font-semibold'
                    }
                  >
                    {readiness.video_ready ? 'Ready for Processing' : 'Blocked / Unreadable'}
                  </span>
                </div>
                <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
                  <span className="text-slate-500 block">Reference Coverage</span>
                  <span
                    className={
                      readiness.reference_ready ? 'text-emerald-400 font-semibold' : 'text-amber-300 font-semibold'
                    }
                  >
                    {readiness.reference_ready ? 'Available' : 'Incomplete / Optional'}
                  </span>
                </div>
                <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
                  <span className="text-slate-500 block">Context Completeness</span>
                  <span className="text-slate-100 font-semibold">{readiness.context_completeness}</span>
                </div>
              </div>

              {readiness.blocking_issues.length > 0 && (
                <div className="bg-rose-500/10 border border-rose-500/30 rounded-lg p-3.5 space-y-1.5 text-xs">
                  <div className="font-semibold text-rose-200 flex items-center gap-1.5">
                    <ShieldAlert className="w-4 h-4 text-rose-400" />
                    Blocking Technical Issues
                  </div>
                  {readiness.blocking_issues.map((b, i) => (
                    <div key={i} className="text-rose-200/90">
                      • [{b.code}] {b.message}
                    </div>
                  ))}
                </div>
              )}

              {readiness.warnings.length > 0 && (
                <div className="bg-amber-500/10 border border-amber-500/30 rounded-lg p-3.5 space-y-1 text-xs">
                  <div className="font-semibold text-amber-200">
                    Non-Blocking Warnings ({readiness.warnings.length})
                  </div>
                  {readiness.warnings.slice(0, 4).map((w, i) => (
                    <div key={i} className="text-amber-100/90">
                      • [{w.code}] {w.message}
                    </div>
                  ))}
                </div>
              )}

              {readiness.recommended_actions.length > 0 && (
                <div className="text-xs text-slate-300 space-y-1">
                  <div className="font-semibold text-white">Recommended Operator Actions</div>
                  {readiness.recommended_actions.map((act, i) => (
                    <div key={i} className="text-slate-400">
                      → {act}
                    </div>
                  ))}
                </div>
              )}
            </section>
          )}

          {/* B. Video Inspection & Sampled Contact Sheet */}
          {videoRes && (
            <section className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  <Film className="w-4 h-4 text-sky-400" />
                  <h2 className="text-base font-semibold text-white">Video Integrity &amp; Frame Sampling</h2>
                </div>
                {videoRes.sampled_frames.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setSampledModalOpen(true)}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-700 hover:border-slate-600 text-xs text-slate-200"
                  >
                    <ZoomIn className="w-3.5 h-3.5" />
                    Open Sampled Frames ({videoRes.sampled_frame_count})
                  </button>
                )}
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-3 text-xs tabular-nums">
                <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
                  <span className="text-slate-500 block">Status</span>
                  <span className={videoRes.readable ? 'text-emerald-400 font-semibold' : 'text-rose-400 font-semibold'}>
                    {videoRes.readable ? 'Readable' : videoRes.probing_status}
                  </span>
                </div>
                <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
                  <span className="text-slate-500 block">Resolution</span>
                  <span className="text-white font-medium">
                    {videoRes.width && videoRes.height ? `${videoRes.width}x${videoRes.height}` : 'Unavailable'}
                  </span>
                </div>
                <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
                  <span className="text-slate-500 block">Duration</span>
                  <span className="text-white font-medium">
                    {videoRes.duration_s != null ? formatDurationSeconds(videoRes.duration_s) : 'Unavailable'}
                  </span>
                </div>
                <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
                  <span className="text-slate-500 block">FPS</span>
                  <span className="text-white font-medium">
                    {videoRes.fps != null ? videoRes.fps.toFixed(2) : 'Unavailable'}
                  </span>
                </div>
                <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
                  <span className="text-slate-500 block">Frames</span>
                  <span className="text-white font-medium">
                    {videoRes.frame_count != null ? videoRes.frame_count.toLocaleString() : 'Unavailable'}
                  </span>
                </div>
                <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
                  <span className="text-slate-500 block">Container / Codec</span>
                  <span className="text-white font-medium uppercase">
                    {[videoRes.container_format, videoRes.codec_fourcc].filter(Boolean).join(' / ') || 'n/a'}
                  </span>
                </div>
              </div>

              {videoRes.contact_sheet_relative_path && (
                <div className="space-y-2">
                  <div className="text-xs font-medium text-slate-300">
                    Deterministic Sampled Contact Sheet ({videoRes.sampled_frame_count} frames across match timeline)
                  </div>
                  <div className="border border-slate-800 rounded-xl overflow-hidden bg-slate-950">
                    <img
                      src={getPreprocessingAssetUrl(
                        matchId,
                        activeBundle.analysis_id,
                        videoRes.contact_sheet_relative_path
                      )}
                      alt="Sampled frames contact sheet"
                      className="w-full max-h-[380px] object-contain"
                    />
                  </div>
                </div>
              )}

              {videoRes.quality_warnings.length > 0 && (
                <div className="text-xs text-amber-300 space-y-1">
                  {videoRes.quality_warnings.map((qw, idx) => (
                    <div key={idx}>• {qw}</div>
                  ))}
                </div>
              )}
            </section>
          )}

          {/* C. Categorized Reference Inspection Panel */}
          {refRes && (
            <section className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div>
                  <h2 className="text-base font-semibold text-white flex items-center gap-2">
                    <ImageIcon className="w-4 h-4 text-emerald-400" />
                    Reference Visual Inventory ({refRes.readable_references} / {refRes.total_references} readable)
                  </h2>
                  <p className="text-xs text-slate-400">
                    Image-level measurements only (dimensions, sharpness, exposure, whole-photo RGB average). No kit/player inference claims.
                  </p>
                </div>

                <select
                  value={selectedRefGroup}
                  onChange={(e) => setSelectedRefGroup(e.target.value)}
                  className="px-3 py-1.5 bg-slate-950 border border-slate-800 rounded-lg text-xs text-white"
                >
                  <option value="all">All Categories ({refRes.total_references})</option>
                  {Object.entries(GROUP_LABELS).map(([k, label]) => (
                    <option key={k} value={k}>
                      {label} ({refRes.counts_by_group[k] || 0})
                    </option>
                  ))}
                </select>
              </div>

              {filteredRefItems.length === 0 ? (
                <div className="bg-slate-950/60 border border-slate-800 rounded-lg p-6 text-center text-xs text-slate-400">
                  No reference assets in this category. References remain optional for video tracking.
                </div>
              ) : (
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                  {filteredRefItems.map((item) => (
                    <div
                      key={item.asset_id}
                      className="bg-slate-950/70 border border-slate-800 rounded-xl overflow-hidden flex flex-col"
                    >
                      <div className="h-36 bg-slate-900 flex items-center justify-center relative">
                        {item.preview_relative_path ? (
                          <img
                            src={getPreprocessingAssetUrl(
                              matchId,
                              activeBundle.analysis_id,
                              item.preview_relative_path
                            )}
                            alt={item.original_filename}
                            className="w-full h-full object-cover"
                          />
                        ) : (
                          <span className="text-xs text-rose-400">Unreadable / Missing File</span>
                        )}
                        <span className="absolute top-2 left-2 px-2 py-0.5 rounded bg-slate-950/85 border border-slate-700 text-[10px] text-slate-200">
                          {item.integrity_status}
                        </span>
                      </div>

                      <div className="p-3.5 space-y-2 text-xs flex-1">
                        <div className="font-semibold text-white truncate" title={item.original_filename}>
                          {item.original_filename}
                        </div>
                        <div className="text-slate-400">
                          {item.category} • {item.team || 'Unassigned'}
                          {item.player_name ? ` • ${item.player_name}` : ''}
                          {item.jersey_number ? ` (#${item.jersey_number})` : ''}
                        </div>
                        <div className="grid grid-cols-2 gap-2 text-[11px] text-slate-300 tabular-nums">
                          <span>
                            Dims:{' '}
                            {item.width && item.height ? `${item.width}x${item.height}` : 'n/a'}
                          </span>
                          <span>Format: {item.image_format || 'n/a'}</span>
                          <span>Sharpness: {item.sharpness_laplacian_var ?? 'n/a'}</span>
                          <span>Brightness: {item.mean_brightness ?? 'n/a'}</span>
                        </div>
                        {item.image_level_rgb_mean && (
                          <div className="flex items-center gap-2 text-[11px] text-slate-400">
                            <span
                              className="w-3.5 h-3.5 rounded border border-slate-600 shrink-0"
                              style={{
                                backgroundColor: `rgb(${item.image_level_rgb_mean[0]}, ${item.image_level_rgb_mean[1]}, ${item.image_level_rgb_mean[2]})`,
                              }}
                            />
                            <span>Whole-photo RGB avg (non-kit metric)</span>
                          </div>
                        )}
                        {[...item.metadata_warnings, ...item.quality_warnings].length > 0 && (
                          <div className="text-[11px] text-amber-300 pt-1 border-t border-slate-800 space-y-0.5">
                            {[...item.metadata_warnings, ...item.quality_warnings].map((w, i) => (
                              <div key={i}>• {w}</div>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>
          )}
        </>
      ) : (
        <section className="bg-slate-900/50 border border-slate-800 rounded-xl p-10 text-center space-y-3">
          <Clock className="w-9 h-9 text-slate-500 mx-auto" />
          <h3 className="text-base font-semibold text-white">No Input Analysis Completed Yet</h3>
          <p className="text-sm text-slate-400 max-w-lg mx-auto">
            Click <strong className="text-emerald-300">Analyze Inputs</strong> to verify your match
            video, extract evenly spaced sample frames, audit reference photos, and compute an
            evidence-backed readiness assessment.
          </p>
        </section>
      )}

      {/* Sampled Frames Modal */}
      {sampledModalOpen && videoRes && activeBundle && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4"
          onClick={() => setSampledModalOpen(false)}
        >
          <div
            className="bg-slate-900 border border-slate-800 rounded-xl max-w-4xl w-full max-h-[88vh] overflow-y-auto p-5 space-y-4"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <h3 className="text-base font-semibold text-white">
                Sampled Video Frames ({videoRes.sampled_frames.length})
              </h3>
              <button
                type="button"
                onClick={() => setSampledModalOpen(false)}
                className="p-1 text-slate-400 hover:text-white"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              {videoRes.sampled_frames.map((sf) => (
                <div
                  key={sf.frame_index}
                  className="bg-slate-950 border border-slate-800 rounded-lg overflow-hidden text-xs"
                >
                  {sf.preview_relative_path && (
                    <img
                      src={getPreprocessingAssetUrl(
                        matchId,
                        activeBundle.analysis_id,
                        sf.preview_relative_path
                      )}
                      alt={`Frame ${sf.frame_index}`}
                      className="w-full h-44 object-cover"
                    />
                  )}
                  <div className="p-3 space-y-1 tabular-nums">
                    <div className="flex justify-between font-semibold text-white">
                      <span>Frame #{sf.frame_index}</span>
                      <span>{sf.timestamp_s != null ? `${sf.timestamp_s.toFixed(2)}s` : 'n/a'}</span>
                    </div>
                    <div className="text-slate-400">
                      Brightness: {sf.mean_brightness} • Sharpness: {sf.sharpness_laplacian_var}
                    </div>
                    {sf.exposure_warning && (
                      <div className="text-amber-300">{sf.exposure_warning}</div>
                    )}
                    {sf.blur_warning && <div className="text-amber-300">{sf.blur_warning}</div>}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Detailed Warnings Modal */}
      {warningsModalOpen && readiness && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4"
          onClick={() => setWarningsModalOpen(false)}
        >
          <div
            className="bg-slate-900 border border-slate-800 rounded-xl max-w-2xl w-full max-h-[85vh] overflow-y-auto p-5 space-y-4"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <h3 className="text-base font-semibold text-white">Input Findings &amp; Warnings</h3>
              <button
                type="button"
                onClick={() => setWarningsModalOpen(false)}
                className="p-1 text-slate-400 hover:text-white"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <div className="space-y-2.5 text-xs">
              {[...readiness.blocking_issues, ...readiness.warnings].map((f, idx) => (
                <div
                  key={idx}
                  className={cn(
                    'p-3 rounded-lg border space-y-1',
                    f.severity === 'blocking'
                      ? 'bg-rose-500/10 border-rose-500/30 text-rose-200'
                      : 'bg-amber-500/10 border-amber-500/30 text-amber-100'
                  )}
                >
                  <div className="font-semibold">
                    [{f.severity.toUpperCase()}] {f.code} ({f.category})
                  </div>
                  <div>{f.message}</div>
                  {f.recommended_action && (
                    <div className="text-slate-300">Action: {f.recommended_action}</div>
                  )}
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

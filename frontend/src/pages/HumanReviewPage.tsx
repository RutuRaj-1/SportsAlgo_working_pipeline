// frontend/src/pages/HumanReviewPage.tsx
import { browserStorage, loadReviewerName, requireReviewerName, saveReviewerName } from '../lib/reviewerName'
import React, { useEffect, useMemo, useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { GroupReviewWorkspace } from '../components/review/GroupReviewWorkspace'
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  ClipboardCheck,
  Clock,
  HelpCircle,
  History,
  Info,
  Loader2,
  RefreshCw,
  UserPlus,
  Users,
  X,
} from 'lucide-react'
import {
  fetchMatch,
  fetchMatchJobs,
  fetchRoster,
  fetchTracklets,
  fetchVerifiedReferences,
  generateMatchIdentity,
  submitIdentityReview,
} from '../services/api'
import { useMatchStore } from '../store/useMatchStore'
import { StatusBadge } from '../components/ui/StatusBadge'
import { ReconciliationWorkspaceSection } from '../components/identity/ReconciliationWorkspaceSection'
import { CanonicalPlayerMappingSection } from '../components/identity/CanonicalPlayerMappingSection'
import { GroundTruthAnnotationSection } from '../components/identity/GroundTruthAnnotationSection'
import { EvaluationDashboardSection } from '../components/identity/EvaluationDashboardSection'
import { cn, formatIsoTimestamp } from '../lib/utils'
import type {
  CandidateIdentity,
  HumanReviewAction,
  IdentityReviewRecord,
  Match,
  ProcessingJob,
  ReviewAuditEvent,
  RosterManifest,
  Tracklet,
} from '../types'

import {
  computePagination,
  DEFAULT_TRACKLET_PAGE_SIZE,
  LIFECYCLE_STATE_OPTIONS,
} from '../lib/trackletState'

export const HumanReviewPage: React.FC = () => {
  const { matchId: routeMatchId } = useParams<{ matchId: string }>()
  const { activeMatchId, setActiveMatch } = useMatchStore()
  const matchId = routeMatchId || activeMatchId

  const [match, setMatch] = useState<Match | null>(null)
  const [roster, setRoster] = useState<RosterManifest | null>(null)
  const [completedJobs, setCompletedJobs] = useState<ProcessingJob[]>([])
  const [searchParams, setSearchParams] = useSearchParams()
  type ReviewTab = 'group' | 'canonical' | 'reconciliation' | 'ground_truth' | 'evaluation' | 'tracklets'
  const tabParam = searchParams.get('tab') as ReviewTab | null
  const workspaceTab: ReviewTab = tabParam && ['group', 'canonical', 'reconciliation', 'ground_truth', 'evaluation', 'tracklets'].includes(tabParam)
    ? tabParam : 'group'
  const setWorkspaceTab = (tab: ReviewTab) =>
    setSearchParams((prev) => { const next = new URLSearchParams(prev); next.set('tab', tab); return next }, { replace: true })
  const [tracklets, setTracklets] = useState<Tracklet[]>([])
  const [totalTracklets, setTotalTracklets] = useState(0)
  const [offset, setOffset] = useState(0)
  const [pageSize] = useState(DEFAULT_TRACKLET_PAGE_SIZE)
  const [initialized, setInitialized] = useState(false)
  const [jobId, setJobId] = useState<string | null>(null)
  const [staleness, setStaleness] = useState<{ exists: boolean; is_stale: boolean; stale_reasons: string[] } | null>(null)
  const [auditHistory, setAuditHistory] = useState<ReviewAuditEvent[]>([])
  const [reviewLog, setReviewLog] = useState<IdentityReviewRecord[]>([])
  const [selectedTrackId, setSelectedTrackId] = useState<number | null>(null)
  const [stateFilter, setStateFilter] = useState<string>('all')

  const [loading, setLoading] = useState(true)
  const [generating, setGenerating] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [trackletsError, setTrackletsError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  const [reviewerName, setReviewerName] = useState(() => loadReviewerName(browserStorage()))
  const [reviewNotes, setReviewNotes] = useState('')
  const [ackOverlap, setAckOverlap] = useState(false)

  // Roster-constrained Manual Assign / Reassign Modal
  const [manualModalOpen, setManualModalOpen] = useState(false)
  const [manualActionType, setManualActionType] = useState<'manual_assign' | 'reassign'>('manual_assign')
  const [manualPlayerId, setManualPlayerId] = useState('')

  const loadData = async (nextOffset = offset, nextFilter = stateFilter, targetJobOverride?: string | null) => {
    if (!matchId) {
      setLoading(false)
      return
    }
    const activeJobArg = targetJobOverride !== undefined ? targetJobOverride : jobId
    try {
      setLoading(true)
      setError(null)
      setTrackletsError(null)
      const [matchResult, jobsResult, rosterResult, trackletsResult, refsResult] = await Promise.allSettled([
        fetchMatch(matchId),
        fetchMatchJobs(matchId),
        fetchRoster(matchId),
        fetchTracklets(matchId, {
          job_id: activeJobArg || undefined,
          lifecycle_state: nextFilter !== 'all' ? nextFilter : undefined,
          limit: pageSize,
          offset: nextOffset,
        }),
        fetchVerifiedReferences(matchId),
      ])

      if (matchResult.status === 'fulfilled') {
        setMatch(matchResult.value)
        setActiveMatch(matchResult.value)
      }
      let resolvedCvJobs: ProcessingJob[] = []
      if (jobsResult.status === 'fulfilled') {
        resolvedCvJobs = (jobsResult.value || []).filter(
          (j) => j.status === 'completed' && j.pipeline_id !== 'input_analysis'
        )
        setCompletedJobs(resolvedCvJobs)
      }
      if (rosterResult.status === 'fulfilled') {
        setRoster(rosterResult.value)
        const activePlrs = (rosterResult.value?.players || []).filter((p) => p.status === 'active')
        if (activePlrs.length > 0 && !manualPlayerId) {
          setManualPlayerId(activePlrs[0].player_id)
        }
      }
      if (refsResult.status === 'fulfilled') {
        setReviewLog(refsResult.value || [])
      }

      if (trackletsResult.status === 'fulfilled') {
        const res = trackletsResult.value
        const list = res.tracklets || []
        setTracklets(list)
        setTotalTracklets(res.total ?? list.length)
        setInitialized(Boolean(res.initialized))
        setJobId(activeJobArg || res.job_id || resolvedCvJobs[0]?.job_id || null)
        setStaleness(res.staleness ?? null)
        setAuditHistory(res.audit_history || [])

        setSelectedTrackId((prev) => {
          if (prev && list.some((t) => t.track_id === prev)) return prev
          const firstPending = list.find(
            (t) =>
              t.lifecycle_state === 'CANDIDATE_AVAILABLE' ||
              t.lifecycle_state === 'UNREVIEWED' ||
              t.human_review_status === 'pending'
          )
          return firstPending?.track_id ?? list[0]?.track_id ?? null
        })
      } else {
        setTrackletsError(trackletsResult.reason?.message || 'Failed to load tracklets from backend.')
        if (!activeJobArg && resolvedCvJobs[0]?.job_id) {
          setJobId(resolvedCvJobs[0].job_id)
        }
      }

      if (matchResult.status === 'rejected') {
        setError(matchResult.reason?.message || 'Failed to load match details.')
      }
    } catch (err: any) {
      setError(err?.message || 'Failed to load human verification workspace.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    setOffset(0)
  }, [matchId])

  useEffect(() => {
    loadData(offset, stateFilter)
  }, [matchId, offset, stateFilter])

  const filteredTracklets = tracklets
  const pagination = useMemo(
    () => computePagination(totalTracklets, pageSize, offset),
    [totalTracklets, pageSize, offset]
  )

  const selectedTrack = useMemo(
    () => tracklets.find((t) => t.track_id === selectedTrackId) || null,
    [tracklets, selectedTrackId]
  )

  const activePlayers = useMemo(
    () => (roster?.players || []).filter((p) => p.status === 'active'),
    [roster]
  )

  const handleGenerateIdentity = async () => {
    if (!matchId) return
    try {
      setGenerating(true)
      setError(null)
      setNotice(null)
      const res = await generateMatchIdentity(matchId, { job_id: jobId || undefined, extract_crops: true })
      const counts = res.manifest?.counts || {}
      setNotice(
        `Generated ${counts.tracklets ?? 0} tracklets, ${counts.crops_extracted ?? 0} crops, ` +
          `${counts.valid_reference_features ?? 0} Swin6 ref feature(s), and proposals for ${counts.tracklets_with_candidates ?? 0} tracklet(s).`
      )
      await loadData()
    } catch (err: any) {
      setError(err?.message || 'Failed to generate identity evidence for completed CV run.')
    } finally {
      setGenerating(false)
    }
  }

  const submitDecision = async (
    action: HumanReviewAction,
    opts?: { candidate?: CandidateIdentity; rosterPlayerId?: string }
  ) => {
    if (!matchId || !selectedTrack) return
    try {
      setSubmitting(true)
      setError(null)
      setNotice(null)

      const payload = {
        track_id: selectedTrack.track_id,
        job_id: jobId || selectedTrack.job_id,
        action,
        candidate_id: opts?.candidate?.candidate_id,
        assigned_player_id: opts?.rosterPlayerId || opts?.candidate?.player_id,
        notes: reviewNotes.trim() || undefined,
        reviewer: requireReviewerName(reviewerName),
        acknowledge_overlap: ackOverlap,
      }

      const res = await submitIdentityReview(matchId, payload)
      setNotice(res.message || `Recorded "${action}" for Track #${selectedTrack.track_id}.`)
      setReviewNotes('')
      setAckOverlap(false)
      setManualModalOpen(false)
      await loadData()
    } catch (err: any) {
      setError(err?.message || 'Failed to persist human review decision.')
    } finally {
      setSubmitting(false)
    }
  }

  const handleManualAssignSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!manualPlayerId) {
      setError('Select an active roster player before assigning. Add players in Match Roster first.')
      return
    }
    await submitDecision(manualActionType, { rosterPlayerId: manualPlayerId })
  }

  if (!matchId) {
    return (
      <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-10 text-center max-w-xl mx-auto mt-8">
        <ClipboardCheck className="w-10 h-10 text-slate-500 mx-auto mb-3" />
        <h2 className="text-lg font-semibold text-white">No Match Selected</h2>
        <p className="text-sm text-slate-400 mt-1 mb-5">
          Select a match first to verify identity proposals and audit tracklet decisions.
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
        Loading human verification workspace...
      </div>
    )
  }

  const isAlreadyAssigned =
    selectedTrack?.lifecycle_state === 'CONFIRMED' || selectedTrack?.lifecycle_state === 'MANUALLY_ASSIGNED'

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 text-xs text-slate-400 mb-1">
            <Link to={`/matches/${matchId}`} className="hover:text-slate-200">{match?.name || 'Match'}</Link>
            <span>/</span>
            <span className="text-emerald-400 font-medium">Human Identity Review</span>
          </div>
          <h1 className="text-2xl font-bold text-white tracking-tight">Human Verification & Audit Queue</h1>
          <p className="text-sm text-slate-400 mt-1">
            AI proposes uncalibrated similarity evidence. Operators verify against crops and roster references. Decisions never auto-confirm.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <Link
            to={`/matches/${matchId}/roster`}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border border-slate-700 hover:border-slate-600 bg-slate-900 text-xs text-slate-200 font-medium"
          >
            <Users className="w-3.5 h-3.5" />
            Roster ({activePlayers.length})
          </Link>
          <button
            type="button"
            disabled={generating}
            onClick={handleGenerateIdentity}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold text-xs disabled:opacity-50"
          >
            {generating ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <RefreshCw className="w-3.5 h-3.5" />}
            {initialized ? 'Refresh Crops & Candidates' : 'Extract Crops & Candidates'}
          </button>
          {workspaceTab !== 'group' && <label className="text-xs text-slate-400 flex items-center gap-2 ml-1">
            Reviewer:
            <input
              type="text"
              value={reviewerName}
              onChange={(e) => { setReviewerName(e.target.value); saveReviewerName(browserStorage(), e.target.value) }}
              placeholder="Your name (required)"
              aria-label="Reviewer name (required for decisions)"
              className="px-2.5 py-1.5 bg-slate-900 border border-slate-700 rounded-lg text-xs text-white w-40"
            />
          </label>}
        </div>
      </div>

      {staleness?.is_stale && (
        <div className="bg-amber-500/10 border border-amber-500/30 rounded-xl p-4 flex items-start gap-3 text-xs text-amber-100">
          <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
          <div>
            <div className="font-semibold text-amber-200">Derived Identity Artifacts Are Stale</div>
            <p className="mt-0.5">{staleness.stale_reasons.join(' • ')} Click <strong>Refresh Crops & Candidates</strong> (prior review history is preserved).</p>
          </div>
        </div>
      )}

      {error && (
        <div className="bg-rose-500/10 border border-rose-500/30 text-rose-300 text-sm px-4 py-3 rounded-lg">{error}</div>
      )}
      {notice && (
        <div className="bg-emerald-500/10 border border-emerald-500/30 text-emerald-300 text-sm px-4 py-3 rounded-lg flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 shrink-0" />
          <span>{notice}</span>
        </div>
      )}

      {/* Workspace Mode Tabs */}
      <div className="flex flex-wrap items-center gap-2 border-b border-slate-800 pb-3" role="tablist" aria-label="Identity review views">
        <button
          type="button"
          role="tab"
          aria-selected={workspaceTab === 'group'}
          onClick={() => setWorkspaceTab('group')}
          className={`px-3.5 py-2 rounded-lg text-xs font-semibold transition-colors ${
            workspaceTab === 'group'
              ? 'bg-emerald-500 text-slate-950'
              : 'bg-slate-900 border border-slate-800 text-slate-300 hover:text-white'
          }`}
        >
          Group review (machine proposals)
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={workspaceTab === 'canonical'}
          onClick={() => setWorkspaceTab('canonical')}
          className={`px-3.5 py-2 rounded-lg text-xs font-semibold transition-colors ${
            workspaceTab === 'canonical'
              ? 'bg-emerald-500 text-slate-950'
              : 'bg-slate-900 border border-slate-800 text-slate-300 hover:text-white'
          }`}
        >
          Roster mapping (legacy)
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={workspaceTab === 'reconciliation'}
          onClick={() => setWorkspaceTab('reconciliation')}
          className={`px-3.5 py-2 rounded-lg text-xs font-semibold transition-colors ${
            workspaceTab === 'reconciliation'
              ? 'bg-emerald-500 text-slate-950'
              : 'bg-slate-900 border border-slate-800 text-slate-300 hover:text-white'
          }`}
        >
          Pair review (candidates)
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={workspaceTab === 'tracklets'}
          onClick={() => setWorkspaceTab('tracklets')}
          className={`px-3.5 py-2 rounded-lg text-xs font-semibold transition-colors ${
            workspaceTab === 'tracklets'
              ? 'bg-emerald-500 text-slate-950'
              : 'bg-slate-900 border border-slate-800 text-slate-300 hover:text-white'
          }`}
        >
          Tracklet Queue ({totalTracklets})
        </button>
        <Link to={`/matches/${matchId}/identities`} className="px-3.5 py-2 rounded-lg text-xs font-semibold bg-slate-900 border border-slate-800 text-slate-300 hover:text-white">
          Canonical identities →
        </Link>
        <Link to={`/matches/${matchId}/evaluation`} className="px-3.5 py-2 rounded-lg text-xs font-semibold bg-slate-900 border border-slate-800 text-slate-300 hover:text-white">
          Ground truth & evaluation →
        </Link>
      </div>

      {workspaceTab === 'group' ? (
        <GroupReviewWorkspace
          matchId={matchId}
          jobId={searchParams.get('job') || jobId || completedJobs[0]?.job_id || null}
          reviewer={reviewerName}
          onReviewerChange={(v) => { setReviewerName(v); saveReviewerName(browserStorage(), v) }}
          onOpenPairReview={() => setWorkspaceTab('reconciliation')}
        />
      ) : workspaceTab === 'canonical' ? (
        <CanonicalPlayerMappingSection
          matchId={matchId}
          matchName={match?.name || 'Match'}
          jobId={jobId}
          completedJobs={completedJobs}
          roster={roster}
          reviewerName={reviewerName}
          onSelectJob={(nextJobId) => {
            setJobId(nextJobId)
            setOffset(0)
            loadData(0, stateFilter, nextJobId)
          }}
          onReviewCommitted={() => loadData(offset, stateFilter)}
        />
      ) : workspaceTab === 'reconciliation' ? (
        <ReconciliationWorkspaceSection
          matchId={matchId}
          matchName={match?.name || 'Match'}
          jobId={jobId}
          completedJobs={completedJobs}
          roster={roster}
          reviewerName={reviewerName}
          onSelectJob={(nextJobId) => {
            setJobId(nextJobId)
            setOffset(0)
            loadData(0, stateFilter, nextJobId)
          }}
          onReviewCommitted={() => loadData(offset, stateFilter)}
        />
      ) : workspaceTab === 'ground_truth' ? (
        <GroundTruthAnnotationSection
          matchId={matchId}
          matchName={match?.name || 'Match'}
          jobId={jobId}
          completedJobs={completedJobs}
          roster={roster}
          annotatorId={reviewerName}
          onSelectJob={(nextJobId) => {
            setJobId(nextJobId)
            setOffset(0)
            loadData(0, stateFilter, nextJobId)
          }}
        />
      ) : workspaceTab === 'evaluation' ? (
        <EvaluationDashboardSection
          matchId={matchId}
          matchName={match?.name || 'Match'}
          jobId={jobId}
          completedJobs={completedJobs}
          onSelectJob={(nextJobId) => {
            setJobId(nextJobId)
            setOffset(0)
            loadData(0, stateFilter, nextJobId)
          }}
        />
      ) : trackletsError ? (
        <div className="bg-rose-500/10 border border-rose-500/30 rounded-xl p-6 flex items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="text-sm font-semibold text-rose-300">Failed to Load Identity Review Tracklets</div>
            <p className="text-xs text-rose-200/80">{trackletsError}</p>
          </div>
          <button
            type="button"
            onClick={() => loadData(offset, stateFilter)}
            className="px-3.5 py-2 rounded-lg bg-rose-500 hover:bg-rose-600 text-slate-950 font-semibold text-xs shrink-0"
          >
            Retry
          </button>
        </div>
      ) : !initialized ? (
        <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-8 space-y-4">
          <div className="flex items-start gap-3">
            <Info className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
            <div className="space-y-1.5">
              <h2 className="text-base font-semibold text-white">
                Identity Evidence Not Yet Generated
              </h2>
              <p className="text-sm text-slate-300 leading-relaxed max-w-3xl">
                Ensure a CV tracking pipeline job has completed (<code className="text-slate-200">stage_9_final.parquet</code>), register roster players, and click{' '}
                <strong>Extract Crops & Candidates</strong> above to inspect tracklet crops and reference similarities.
              </p>
              <p className="text-xs text-slate-400">
                Recorded match review records: <strong>{reviewLog.length}</strong>.
              </p>
            </div>
          </div>
          <div className="flex gap-3 pt-1">
            <button
              type="button"
              disabled={generating}
              onClick={handleGenerateIdentity}
              className="px-4 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold text-xs disabled:opacity-50"
            >
              {generating ? 'Extracting Crops & Candidates...' : 'Generate Tracklet Crops & Candidates'}
            </button>
            <Link to={`/matches/${matchId}/processing`} className="px-4 py-2 rounded-lg border border-slate-700 text-slate-200 text-xs font-medium">
              Go to CV Processing
            </Link>
            <Link to={`/matches/${matchId}/roster`} className="px-4 py-2 rounded-lg border border-slate-700 text-slate-200 text-xs font-medium">
              Manage Match Roster
            </Link>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
          {/* Left Queue */}
          <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-4 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold text-white">Tracklets ({totalTracklets})</h2>
                {totalTracklets > 0 && (
                  <p className="text-[11px] text-slate-400 tabular-nums">
                    Showing {pagination.startRecord}–{pagination.endRecord} of {pagination.total}
                  </p>
                )}
              </div>
              <select
                value={stateFilter}
                onChange={(e) => {
                  setOffset(0)
                  setStateFilter(e.target.value)
                }}
                className="px-2 py-1 bg-slate-950 border border-slate-800 rounded text-[11px] text-slate-200"
              >
                {LIFECYCLE_STATE_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>{opt.label}</option>
                ))}
              </select>
            </div>

            <div className="space-y-2 max-h-[600px] overflow-y-auto pr-1">
              {filteredTracklets.length === 0 ? (
                <div className="bg-slate-950/60 border border-slate-800 rounded-lg p-5 text-center space-y-2">
                  <p className="text-xs text-slate-300">No tracklets match the selected lifecycle filter.</p>
                  {stateFilter !== 'all' && (
                    <button
                      type="button"
                      onClick={() => {
                        setOffset(0)
                        setStateFilter('all')
                      }}
                      className="px-3 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 font-medium"
                    >
                      Show All Tracklets
                    </button>
                  )}
                </div>
              ) : (
                filteredTracklets.map((t) => {
                  const state = t.lifecycle_state || t.human_review_status
                  return (
                    <button
                      key={t.track_id}
                      type="button"
                      onClick={() => {
                        setSelectedTrackId(t.track_id)
                        setError(null)
                      }}
                      className={cn(
                        'w-full text-left p-3 rounded-lg border transition-colors space-y-1',
                        selectedTrackId === t.track_id
                          ? 'bg-emerald-500/10 border-emerald-500/40'
                          : 'bg-slate-950/60 border-slate-800 hover:border-slate-700'
                      )}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-sm font-semibold text-white tabular-nums">
                          {t.tracklet_id || `Track #${t.track_id}`}
                        </span>
                        <StatusBadge status={state} />
                      </div>
                      <div className="text-xs text-slate-400 tabular-nums">
                        Track #{t.track_id} • Frames {t.start_frame}–{t.end_frame} ({t.duration_seconds.toFixed(1)}s)
                      </div>
                      <div className="text-xs truncate">
                        {t.confirmed_player_name ? (
                          <span className="text-emerald-300 font-medium">Verified: {t.confirmed_player_name}</span>
                        ) : t.candidates[0] ? (
                          <span className="text-sky-300">
                            Top Proposal: {t.candidates[0].name} (sim {t.candidates[0].similarity_score?.toFixed(3) ?? 'n/a'})
                          </span>
                        ) : (
                          <span className="text-slate-400">{t.embedding_quality || 'No candidate proposed'}</span>
                        )}
                      </div>
                    </button>
                  )
                })
              )}
            </div>

            {pagination.totalPages > 1 && (
              <div className="flex items-center justify-between gap-2 pt-2 border-t border-slate-800 text-[11px] text-slate-300">
                <span className="tabular-nums">
                  Page {pagination.currentPage} / {pagination.totalPages}
                </span>
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    disabled={!pagination.hasPrev}
                    onClick={() => setOffset(0)}
                    className="px-2 py-1 rounded border border-slate-800 bg-slate-950 hover:border-slate-700 disabled:opacity-40"
                  >
                    First
                  </button>
                  <button
                    type="button"
                    disabled={!pagination.hasPrev}
                    onClick={() => setOffset(pagination.prevOffset)}
                    className="px-2 py-1 rounded border border-slate-800 bg-slate-950 hover:border-slate-700 disabled:opacity-40 inline-flex items-center gap-0.5"
                  >
                    <ChevronLeft className="w-3 h-3" />
                    Prev
                  </button>
                  <button
                    type="button"
                    disabled={!pagination.hasNext}
                    onClick={() => setOffset(pagination.nextOffset)}
                    className="px-2 py-1 rounded border border-slate-800 bg-slate-950 hover:border-slate-700 disabled:opacity-40 inline-flex items-center gap-0.5"
                  >
                    Next
                    <ChevronRight className="w-3 h-3" />
                  </button>
                  <button
                    type="button"
                    disabled={!pagination.hasNext}
                    onClick={() => setOffset(pagination.lastPageOffset)}
                    className="px-2 py-1 rounded border border-slate-800 bg-slate-950 hover:border-slate-700 disabled:opacity-40"
                  >
                    Last
                  </button>
                </div>
              </div>
            )}
          </div>

          {/* Right Evidence & Decision Workspace */}
          <div className="xl:col-span-2 bg-slate-900/60 border border-slate-800 rounded-xl p-5 space-y-5">
            {selectedTrack ? (
              <>
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
                  <div>
                    <div className="flex items-center gap-2">
                      <h2 className="text-lg font-bold text-white tabular-nums">
                        {selectedTrack.tracklet_id || `Track #${selectedTrack.track_id}`}
                      </h2>
                      <span className="text-xs text-slate-400">(Original Track #{selectedTrack.track_id})</span>
                    </div>
                    <p className="text-xs text-slate-400 tabular-nums mt-0.5">
                      Observed {selectedTrack.duration_frames} unique frame(s) • Span {selectedTrack.start_frame}–{selectedTrack.end_frame}{' '}
                      ({selectedTrack.first_timestamp_s != null ? `${selectedTrack.first_timestamp_s}s–${selectedTrack.last_timestamp_s}s` : 'timestamp n/a'}) •{' '}
                      {selectedTrack.internal_gap_count ?? 0} gap(s)
                    </p>
                  </div>
                  <StatusBadge status={selectedTrack.lifecycle_state || selectedTrack.human_review_status} />
                </div>

                {selectedTrack.confirmed_player_name && (
                  <div className="bg-emerald-500/10 border border-emerald-500/30 rounded-lg p-3 flex flex-wrap items-center justify-between gap-2 text-xs">
                    <div>
                      <span className="text-slate-300">Current Verified Identity: </span>
                      <strong className="text-white">{selectedTrack.confirmed_player_name}</strong>
                      {selectedTrack.confirmed_team_name && <span className="text-emerald-300 ml-1">({selectedTrack.confirmed_team_name})</span>}
                    </div>
                    <button
                      type="button"
                      onClick={() => {
                        setManualActionType('reassign')
                        setManualModalOpen(true)
                      }}
                      className="px-3 py-1 rounded bg-slate-900 border border-slate-700 hover:border-emerald-500/50 text-slate-200 font-medium"
                    >
                      Reassign Identity
                    </button>
                  </div>
                )}

                {/* Representative Crops Viewer */}
                <div className="space-y-2">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-semibold text-white">
                      Representative Video Crops ({selectedTrack.crops?.length ?? 0})
                    </h3>
                    <span className="text-[11px] text-slate-400 tabular-nums">
                      Mean Height: {selectedTrack.mean_crop_height != null ? `${selectedTrack.mean_crop_height} px` : 'n/a'} •{' '}
                      Swin6 Valid: {selectedTrack.valid_embedding_count ?? 0} ({Math.round((selectedTrack.embedding_coverage_ratio ?? 0) * 100)}%) •{' '}
                      {selectedTrack.embedding_quality || selectedTrack.embedding_status}
                    </span>
                  </div>

                  {selectedTrack.crops && selectedTrack.crops.length > 0 ? (
                    <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-3">
                      {selectedTrack.crops.map((crp) => (
                        <div key={crp.crop_id} className="bg-slate-950/70 border border-slate-800 rounded-lg p-2 space-y-1.5 text-[11px]">
                          {crp.url ? (
                            <img
                              src={crp.url}
                              alt={`${crp.slot} frame ${crp.frame_id}`}
                              loading="lazy"
                              className="w-full h-32 object-contain bg-slate-900 rounded"
                            />
                          ) : (
                            <div className="w-full h-32 flex items-center justify-center bg-slate-900 rounded text-rose-300 text-[10px]">
                              {crp.extraction_status}
                            </div>
                          )}
                          <div className="flex items-center justify-between text-slate-300 font-medium">
                            <span className="uppercase">{crp.slot}</span>
                            <span className="tabular-nums">f{crp.frame_id}</span>
                          </div>
                          <div className="text-slate-500 tabular-nums">
                            {crp.crop_width}×{crp.crop_height}px {crp.video_timestamp_s != null ? `• ${crp.video_timestamp_s}s` : ''}
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="bg-slate-950/60 border border-slate-800 rounded-lg p-3 text-xs text-slate-400">
                      No crops extracted for this tracklet yet.
                    </div>
                  )}
                </div>

                {/* Ambiguity & Missing Evidence Disclosure */}
                {selectedTrack.ambiguity_detected && (
                  <div className="bg-amber-500/10 border border-amber-500/30 rounded-lg p-3 text-xs text-amber-200 flex items-center gap-2">
                    <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
                    <span>
                      Top candidates have closely matched uncalibrated appearance similarity — review side-by-side crops and reference photos carefully before confirming.
                    </span>
                  </div>
                )}

                {/* Candidate Identity Comparison */}
                <div className="space-y-2.5">
                  <h3 className="text-sm font-semibold text-white">
                    AI Candidate Proposals ({selectedTrack.candidates.length})
                  </h3>

                  {selectedTrack.candidates.length === 0 ? (
                    <div className="bg-slate-950/60 border border-slate-800 rounded-lg p-4 text-xs text-slate-400 space-y-1">
                      <div className="flex items-center gap-2 text-amber-300 font-medium">
                        <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
                        No Candidate Proposed
                      </div>
                      <div>
                        {(selectedTrack.missing_evidence || []).join(' ') ||
                          'Insufficient Swin6 appearance or linked player reference evidence. Assign manually from the roster or mark Unknown.'}
                      </div>
                    </div>
                  ) : (
                    <div className="space-y-3">
                      {selectedTrack.candidates.map((cand) => {
                        const simMean = cand.appearance_similarity_mean ?? cand.similarity_score
                        const simMax = cand.appearance_similarity_max
                        const jerseyLabel = cand.jersey || cand.roster_jersey

                        return (
                          <div
                            key={cand.candidate_id || cand.player_id}
                            className="bg-slate-950/70 border border-slate-800 rounded-xl p-4 space-y-3"
                          >
                            <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3">
                              <div className="space-y-1">
                                <div className="flex flex-wrap items-center gap-2">
                                  <span className="px-1.5 py-0.5 rounded bg-slate-800 text-[10px] text-slate-300 font-semibold">
                                    Rank #{cand.candidate_rank ?? 1}
                                  </span>
                                  <span className="text-sm font-semibold text-white">{cand.name}</span>
                                  {jerseyLabel && (
                                    <span className="text-xs px-1.5 py-0.5 rounded bg-slate-800 text-emerald-300 tabular-nums">
                                      #{jerseyLabel}
                                    </span>
                                  )}
                                  <span className="text-xs text-slate-400">{cand.team}</span>
                                  {cand.previously_rejected && (
                                    <span className="px-1.5 py-0.5 rounded bg-rose-500/20 text-rose-300 text-[10px]">
                                      Previously Rejected
                                    </span>
                                  )}
                                </div>
                                <div className="text-xs text-slate-300 tabular-nums">
                                  Uncalibrated Appearance Similarity:{' '}
                                  <strong className="text-sky-300">
                                    mean {simMean != null ? simMean.toFixed(4) : 'n/a'}
                                  </strong>
                                  {simMax != null && ` • max ${simMax.toFixed(4)}`}
                                  {cand.comparison_modes?.length ? ` • mode: ${cand.comparison_modes.join(', ')}` : ''}
                                </div>
                              </div>

                              <div className="flex items-center gap-2 shrink-0">
                                <button
                                  type="button"
                                  disabled={submitting || isAlreadyAssigned || cand.previously_rejected}
                                  onClick={() => submitDecision('confirm', { candidate: cand })}
                                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold text-xs disabled:opacity-40"
                                >
                                  <Check className="w-3.5 h-3.5" />
                                  Confirm
                                </button>
                                <button
                                  type="button"
                                  disabled={submitting}
                                  onClick={() => submitDecision('reject', { candidate: cand })}
                                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-rose-500/30 hover:bg-rose-500/15 text-rose-300 text-xs disabled:opacity-40"
                                >
                                  <X className="w-3.5 h-3.5" />
                                  Reject
                                </button>
                              </div>
                            </div>

                            {cand.supporting_references && cand.supporting_references.length > 0 && (
                              <div className="flex flex-wrap gap-2">
                                {cand.supporting_references.map((sr) => (
                                  <div key={sr.asset_id} className="flex items-center gap-2 bg-slate-900 border border-slate-800 rounded p-1.5 text-[11px] text-slate-300">
                                    <img src={sr.url} alt={sr.filename || sr.asset_id} className="w-10 h-12 object-cover rounded" />
                                    <span>{sr.filename || sr.asset_id}</span>
                                  </div>
                                ))}
                              </div>
                            )}

                            <div className="text-[11px] space-y-1 text-slate-400">
                              {cand.supporting_evidence.length > 0 && (
                                <div className="text-slate-300">Evidence: {cand.supporting_evidence.join(' | ')}</div>
                              )}
                              {cand.missing_evidence_components && cand.missing_evidence_components.length > 0 && (
                                <div>Missing: {cand.missing_evidence_components.join(' | ')}</div>
                              )}
                              {cand.conflicting_evidence.length > 0 && (
                                <div className="text-amber-300">Warnings: {cand.conflicting_evidence.join(' | ')}</div>
                              )}
                            </div>
                          </div>
                        )
                      })}
                    </div>
                  )}
                </div>

                {/* Notes, Overlap Ack & Manual Controls */}
                <div className="space-y-3 pt-3 border-t border-slate-800">
                  <div>
                    <label className="block text-xs font-medium text-slate-300 mb-1.5">
                      Verification Notes <span className="text-slate-500">(optional)</span>
                    </label>
                    <input
                      type="text"
                      value={reviewNotes}
                      onChange={(e) => setReviewNotes(e.target.value)}
                      placeholder="Reasoning, jersey visibility note, or reassignment rationale..."
                      className="w-full px-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-xs text-white placeholder:text-slate-600"
                    />
                  </div>

                  <label className="inline-flex items-center gap-2 text-xs text-slate-400 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={ackOverlap}
                      onChange={(e) => setAckOverlap(e.target.checked)}
                      className="accent-amber-500"
                    />
                    Acknowledge temporal frame overlap if associating co-present tracklets to the same player
                  </label>

                  <div className="flex flex-wrap gap-2.5">
                    <button
                      type="button"
                      disabled={submitting || activePlayers.length === 0 || isAlreadyAssigned}
                      onClick={() => {
                        setManualActionType('manual_assign')
                        setManualModalOpen(true)
                      }}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-sky-500/15 border border-sky-500/30 hover:bg-sky-500/25 text-sky-300 text-xs font-medium disabled:opacity-40"
                    >
                      <UserPlus className="w-3.5 h-3.5" />
                      Assign Roster Player
                    </button>
                    <button
                      type="button"
                      disabled={submitting}
                      onClick={() => submitDecision('mark_unknown')}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-amber-500/10 border border-amber-500/30 hover:bg-amber-500/20 text-amber-300 text-xs font-medium"
                    >
                      <HelpCircle className="w-3.5 h-3.5" />
                      Mark Unknown
                    </button>
                    <button
                      type="button"
                      disabled={submitting}
                      onClick={() => submitDecision('defer')}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg border border-slate-700 hover:border-slate-600 text-slate-300 text-xs font-medium"
                    >
                      <Clock className="w-3.5 h-3.5" />
                      Defer Review
                    </button>
                  </div>
                </div>
              </>
            ) : null}
          </div>
        </div>
      )}

      {/* Non-Destructive Decision Audit History */}
      {(auditHistory.length > 0 || reviewLog.length > 0) && (
        <section className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 space-y-3">
          <div className="flex items-center gap-2">
            <History className="w-4 h-4 text-emerald-400" />
            <h2 className="text-base font-semibold text-white">
              Immutable Identity Decision Audit History ({auditHistory.length || reviewLog.length})
            </h2>
          </div>
          <div className="overflow-x-auto border border-slate-800 rounded-lg">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-950 text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2 px-3">Tracklet</th>
                  <th className="py-2 px-3">Action / State</th>
                  <th className="py-2 px-3">Assigned Player</th>
                  <th className="py-2 px-3">Previous Assignment</th>
                  <th className="py-2 px-3">Reviewer</th>
                  <th className="py-2 px-3">Notes</th>
                  <th className="py-2 px-3">Timestamp</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {(auditHistory.length > 0 ? auditHistory : reviewLog).map((rec: any, idx: number) => (
                  <tr key={rec.review_id || idx}>
                    <td className="py-2 px-3 font-medium text-white tabular-nums">
                      {rec.tracklet_id || `#${rec.track_id}`}
                    </td>
                    <td className="py-2 px-3">
                      <StatusBadge status={rec.lifecycle_state || rec.action} />
                    </td>
                    <td className="py-2 px-3 text-slate-200">
                      {rec.assigned_player_name || rec.assigned_player_id || '—'}
                    </td>
                    <td className="py-2 px-3 text-slate-400">
                      {rec.previous_player_name ? `${rec.previous_player_name} (${rec.previous_decision_id || ''})` : '—'}
                    </td>
                    <td className="py-2 px-3 text-slate-400">{rec.reviewer || '—'}</td>
                    <td className="py-2 px-3 text-slate-400">{rec.notes || '—'}</td>
                    <td className="py-2 px-3 text-slate-500 tabular-nums">
                      {formatIsoTimestamp(rec.timestamp || rec.created_at)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Roster-Constrained Manual Assignment / Reassignment Modal */}
      {manualModalOpen && selectedTrack && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4">
          <div className="bg-slate-900 border border-slate-800 rounded-xl w-full max-w-md shadow-2xl">
            <div className="flex items-center justify-between px-5 py-4 border-b border-slate-800">
              <h3 className="text-base font-semibold text-white">
                {manualActionType === 'reassign' ? 'Reassign Identity' : 'Assign Roster Player'} —{' '}
                {selectedTrack.tracklet_id || `Track #${selectedTrack.track_id}`}
              </h3>
              <button type="button" onClick={() => setManualModalOpen(false)} className="p-1 text-slate-400 hover:text-white">
                <X className="w-5 h-5" />
              </button>
            </div>
            <form onSubmit={handleManualAssignSubmit} className="p-5 space-y-4">
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1.5">
                  Select Verified Roster Player *
                </label>
                {activePlayers.length === 0 ? (
                  <div className="text-xs text-amber-300 bg-amber-500/10 border border-amber-500/30 rounded p-3">
                    No active players exist in the match roster yet. Add players on the Match Roster page first.
                  </div>
                ) : (
                  <select
                    required
                    value={manualPlayerId}
                    onChange={(e) => setManualPlayerId(e.target.value)}
                    className="w-full px-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-sm text-white"
                  >
                    {activePlayers.map((p) => {
                      const tObj = roster?.teams.find((t) => t.team_id === p.team_id)
                      return (
                        <option key={p.player_id} value={p.player_id}>
                          {p.player_name} {p.jersey_number ? `(#${p.jersey_number})` : ''} — {tObj?.team_name || p.team_id}
                        </option>
                      )
                    })}
                  </select>
                )}
              </div>
              <div className="flex justify-end gap-3 pt-2 border-t border-slate-800">
                <button
                  type="button"
                  onClick={() => setManualModalOpen(false)}
                  className="px-4 py-2 rounded-lg border border-slate-700 text-slate-300 text-sm"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={submitting || activePlayers.length === 0}
                  className="px-4 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold text-sm disabled:opacity-50"
                >
                  {submitting ? 'Saving...' : manualActionType === 'reassign' ? 'Confirm Reassignment' : 'Assign Player'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  )
}

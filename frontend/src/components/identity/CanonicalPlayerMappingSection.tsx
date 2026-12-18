// frontend/src/components/identity/CanonicalPlayerMappingSection.tsx
import { requireReviewerName } from '../../lib/reviewerName'
import React, { useCallback, useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  AlertTriangle,
  ArrowRight,
  Check,
  ChevronLeft,
  ChevronRight,
  Clock,
  HelpCircle,
  Layers,
  Loader2,
  RefreshCw,
  ShieldCheck,
  UserCheck,
  UserPlus,
  Users,
  X,
} from 'lucide-react'
import type {
  AnalysisSummary,
  CanonicalPlayerCard,
  CanonicalPlayerDetailResponse,
  CanonicalPlayerMappingResponse,
  EvidenceSamplesResponse,
  ProcessingJob,
  ReconciliationCandidate,
  RosterManifest,
  Tracklet,
} from '@/types'
import {
  ApiError,
  fetchAnalysisSummary,
  fetchCanonicalPlayerDetail,
  fetchCanonicalPlayerMapping,
  fetchEvidenceSamples,
  fetchReconciliationCandidates,
  fetchTracklets,
  generateJobAnnotatedVideo,
  generateMatchIdentity,
  runJobReconciliation,
  submitIdentityReview,
} from '@/services/api'
import {
  type CanonicalApiFailureInfo,
  computePagination,
  DEFAULT_TRACKLET_PAGE_SIZE,
  resolveCanonicalMappingViewState,
} from '@/lib/trackletState'
import { formatDurationSeconds } from '@/lib/utils'
import { StatusBadge } from '@/components/ui/StatusBadge'

interface CanonicalPlayerMappingSectionProps {
  matchId: string
  matchName: string
  jobId: string | null
  completedJobs: ProcessingJob[]
  roster: RosterManifest | null
  reviewerName: string
  onSelectJob: (jobId: string) => void
  onReviewCommitted: () => Promise<void> | void
}

function formatVideoTimestamp(seconds?: number | null, fallbackFrame?: number | null): string {
  if (typeof seconds === 'number' && Number.isFinite(seconds) && seconds >= 0) {
    return formatDurationSeconds(seconds)
  }
  return fallbackFrame != null ? `f${fallbackFrame}` : '—'
}

function toFailureInfo(endpoint: string, reason: unknown): CanonicalApiFailureInfo {
  if (reason instanceof ApiError) {
    return {
      endpoint,
      url: reason.url,
      status: reason.status,
      detail: reason.detail || reason.message || 'API error',
    }
  }
  const err = reason as { message?: string; status?: number; url?: string } | undefined
  return {
    endpoint,
    url: err?.url,
    status: err?.status,
    detail: err?.message || 'Unexpected request failure',
  }
}

export const CanonicalPlayerMappingSection: React.FC<CanonicalPlayerMappingSectionProps> = ({
  matchId,
  jobId,
  completedJobs,
  roster,
  reviewerName,
  onSelectJob,
  onReviewCommitted,
}) => {
  const [mapping, setMapping] = useState<CanonicalPlayerMappingResponse | null>(null)
  const [analysis, setAnalysis] = useState<AnalysisSummary | null>(null)
  const [evidenceSamples, setEvidenceSamples] = useState<EvidenceSamplesResponse | null>(null)
  const [selectedPlayerId, setSelectedPlayerId] = useState<string | null>(null)
  const [selectedPlayerDetail, setSelectedPlayerDetail] = useState<CanonicalPlayerDetailResponse | null>(null)
  const [recCandidatesByTrk, setRecCandidatesByTrk] = useState<Record<string, ReconciliationCandidate[]>>({})

  const [unassigned, setUnassigned] = useState<Tracklet[]>([])
  const [unassignedTotal, setUnassignedTotal] = useState(0)
  const [unassignedOffset, setUnassignedOffset] = useState(0)
  const [trackletsInitialized, setTrackletsInitialized] = useState(false)
  const [trackletsEvidenceAvailable, setTrackletsEvidenceAvailable] = useState(false)
  const [selectedTrackletId, setSelectedTrackletId] = useState<number | null>(null)

  const [loading, setLoading] = useState(false)
  const [queueLoading, setQueueLoading] = useState(false)
  const [generatingEvidence, setGeneratingEvidence] = useState(false)
  const [runningReconciliation, setRunningReconciliation] = useState(false)
  const [regeneratingVideo, setRegeneratingVideo] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [mappingError, setMappingError] = useState<CanonicalApiFailureInfo | null>(null)
  const [trackletsError, setTrackletsError] = useState<CanonicalApiFailureInfo | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  // Manual assign / reassign confirmation dialog state
  const [assignDialog, setAssignDialog] = useState<{
    track: {
      track_id: number
      tracklet_id?: string
      start_frame: number
      end_frame: number
      first_timestamp_s?: number | null
      last_timestamp_s?: number | null
      appearance_status?: string
      crops?: Tracklet['crops']
    }
    action: 'manual_assign' | 'reassign'
    targetPlayerId: string
    reason: string
  } | null>(null)
  const [assignNotes, setAssignNotes] = useState('')
  const [ackOverlap, setAckOverlap] = useState(false)

  const loadCanonicalWorkspace = useCallback(async (targetOffset = unassignedOffset) => {
    if (!matchId || !jobId) {
      setMapping(null)
      setAnalysis(null)
      setEvidenceSamples(null)
      setUnassigned([])
      setUnassignedTotal(0)
      setTrackletsInitialized(false)
      setTrackletsEvidenceAvailable(false)
      setMappingError(null)
      setTrackletsError(null)
      return
    }

    setLoading(true)
    setQueueLoading(true)
    setError(null)
    setMappingError(null)
    setTrackletsError(null)

    const canonicalEndpoint = `/api/matches/${matchId}/canonical-players?job_id=${encodeURIComponent(jobId)}`
    const trackletsEndpoint = `/api/matches/${matchId}/tracklets?job_id=${encodeURIComponent(
      jobId
    )}&assigned_status=unassigned&limit=${DEFAULT_TRACKLET_PAGE_SIZE}&offset=${targetOffset}`

    const [mapSettled, queueSettled, evSettled, analysisSettled] = await Promise.allSettled([
      fetchCanonicalPlayerMapping(matchId, jobId),
      fetchTracklets(matchId, {
        job_id: jobId,
        assigned_status: 'unassigned',
        limit: DEFAULT_TRACKLET_PAGE_SIZE,
        offset: targetOffset,
      }),
      fetchEvidenceSamples(matchId, jobId, { limit: 1 }),
      fetchAnalysisSummary(matchId, jobId),
    ])

    if (mapSettled.status === 'fulfilled') {
      const mapRes = mapSettled.value
      setMapping(mapRes)
      const activePlayers = mapRes.players || []
      setSelectedPlayerId((prev) => {
        if (prev && activePlayers.some((p) => p.player_id === prev)) return prev
        const firstMapped = activePlayers.find((p) => p.associated_tracklets_count > 0)
        return firstMapped?.player_id || activePlayers[0]?.player_id || null
      })
    } else {
      setMapping(null)
      setMappingError(toFailureInfo(canonicalEndpoint, mapSettled.reason))
    }

    if (queueSettled.status === 'fulfilled') {
      const queueRes = queueSettled.value
      const queueRows = queueRes.tracklets || []
      setUnassigned(queueRows)
      setUnassignedTotal(queueRes.total ?? queueRows.length)
      setTrackletsInitialized(Boolean(queueRes.initialized))
      setTrackletsEvidenceAvailable(Boolean(queueRes.evidence_available))
      setSelectedTrackletId((prev) => {
        if (prev != null && queueRows.some((t) => t.track_id === prev)) return prev
        return queueRows[0]?.track_id ?? null
      })
    } else {
      setUnassigned([])
      setUnassignedTotal(0)
      setTrackletsInitialized(false)
      setTrackletsEvidenceAvailable(false)
      setTrackletsError(toFailureInfo(trackletsEndpoint, queueSettled.reason))
    }

    if (evSettled.status === 'fulfilled') {
      setEvidenceSamples(evSettled.value)
    } else {
      setEvidenceSamples(null)
    }

    if (analysisSettled.status === 'fulfilled') {
      setAnalysis(analysisSettled.value)
    } else {
      setAnalysis(null)
    }

    // Fetch latest persisted reconciliation candidates (best-effort) so unassigned queue displays reappearance suggestions
    if (mapSettled.status === 'fulfilled' && mapSettled.value.reconciliation_summary?.reconciliation_run_id) {
      try {
        const cResp = await fetchReconciliationCandidates(matchId, jobId, {
          run_id: mapSettled.value.reconciliation_summary.reconciliation_run_id,
          limit: 200,
          offset: 0,
        })
        const grouped: Record<string, ReconciliationCandidate[]> = {}
        for (const cand of cResp.candidates || []) {
          if (!grouped[cand.source_tracklet_id]) grouped[cand.source_tracklet_id] = []
          grouped[cand.source_tracklet_id].push(cand)
        }
        setRecCandidatesByTrk(grouped)
      } catch {
        setRecCandidatesByTrk({})
      }
    } else {
      setRecCandidatesByTrk({})
    }

    setLoading(false)
    setQueueLoading(false)
  }, [matchId, jobId, unassignedOffset])

  useEffect(() => {
    if (!matchId || !jobId || !selectedPlayerId || !mapping?.initialized) {
      setSelectedPlayerDetail(null)
      return
    }
    let cancelled = false
    fetchCanonicalPlayerDetail(matchId, jobId, selectedPlayerId)
      .then((res) => {
        if (!cancelled) setSelectedPlayerDetail(res)
      })
      .catch(() => {
        if (!cancelled) setSelectedPlayerDetail(null)
      })
    return () => {
      cancelled = true
    }
  }, [matchId, jobId, selectedPlayerId, mapping?.last_updated, mapping?.initialized])

  const handleRunRetrospectiveReconciliation = async () => {
    if (!matchId || !jobId || runningReconciliation) return
    try {
      setRunningReconciliation(true)
      setError(null)
      setNotice(null)
      const res = await runJobReconciliation(matchId, jobId, {
        reconciliation_mode: 'RETROSPECTIVE',
        force_rebuild: true,
      })
      const runId = res.manifest?.reconciliation_run_id
      setNotice(
        `Retrospective reconciliation complete (${runId || 'run'}) • ${
          res.run_metrics?.total_candidates ?? res.manifest?.candidate_count ?? 0
        } candidate(s) ready for review.`
      )
      await loadCanonicalWorkspace(unassignedOffset)
      await onReviewCommitted()
    } catch (err: any) {
      setError(
        err instanceof ApiError
          ? `${err.url || ''} -> HTTP ${err.status}: ${err.detail}`
          : err?.message || 'Failed to run retrospective reconciliation.'
      )
    } finally {
      setRunningReconciliation(false)
    }
  }

  const handleRegenerateAnnotatedVideo = async () => {
    if (!matchId || !jobId || regeneratingVideo) return
    try {
      setRegeneratingVideo(true)
      setError(null)
      setNotice(null)
      const res = await generateJobAnnotatedVideo(matchId, jobId, { force: true })
      setNotice(
        `${res.message} (rev ${res.annotated_video?.identity_mapping_revision || 'updated'}, ${
          res.annotated_video?.verified_tracklets_count ?? 0
        } verified tracklet(s)).`
      )
      await loadCanonicalWorkspace(unassignedOffset)
    } catch (err: any) {
      setError(
        err instanceof ApiError
          ? `${err.url || ''} -> HTTP ${err.status}: ${err.detail}`
          : err?.message || 'Failed to regenerate canonical annotated video.'
      )
    } finally {
      setRegeneratingVideo(false)
    }
  }

  const handleGenerateEvidence = async () => {
    if (!matchId || !jobId || generatingEvidence) return
    try {
      setGeneratingEvidence(true)
      setError(null)
      setNotice(null)
      const res = await generateMatchIdentity(matchId, {
        job_id: jobId,
        extract_crops: true,
      })
      const evEligible = res?.manifest?.counts?.crops_extracted ?? 0
      const tracksIndexed = res?.manifest?.counts?.tracklets ?? res?.tracklets_index?.tracklet_count ?? 0
      setNotice(
        `Generated identity index (${tracksIndexed} tracklets) and evidence manifest (${evEligible} eligible sample(s)) for ${jobId}.`
      )
      await loadCanonicalWorkspace(0)
      setUnassignedOffset(0)
      await onReviewCommitted()
    } catch (err: any) {
      setError(
        err instanceof ApiError
          ? `${err.url || `/api/matches/${matchId}/identity/generate`} -> HTTP ${err.status}: ${err.detail}`
          : err?.message || 'Failed to generate tracklet identity evidence.'
      )
    } finally {
      setGeneratingEvidence(false)
    }
  }

  useEffect(() => {
    setUnassignedOffset(0)
  }, [matchId, jobId])

  useEffect(() => {
    loadCanonicalWorkspace(unassignedOffset)
  }, [loadCanonicalWorkspace, unassignedOffset])

  const selectedPlayer: CanonicalPlayerCard | null = useMemo(
    () => (mapping?.players || []).find((p) => p.player_id === selectedPlayerId) || null,
    [mapping, selectedPlayerId]
  )

  const selectedUnassignedTrack = useMemo(
    () => unassigned.find((t) => t.track_id === selectedTrackletId) || null,
    [unassigned, selectedTrackletId]
  )

  const pagination = useMemo(
    () => computePagination(unassignedTotal, DEFAULT_TRACKLET_PAGE_SIZE, unassignedOffset),
    [unassignedTotal, unassignedOffset]
  )

  const rosterPlayerCount = useMemo(
    () => (roster ? roster.players.filter((p) => p.status === 'active').length : mapping?.summary?.active_roster_players ?? 0),
    [roster, mapping]
  )

  const evidenceReady = useMemo(() => {
    if (mapping && typeof mapping.evidence_available === 'boolean') return mapping.evidence_available
    if (evidenceSamples?.initialized) return true
    return trackletsEvidenceAvailable
  }, [mapping, evidenceSamples, trackletsEvidenceAvailable])

  const viewState = useMemo(
    () =>
      resolveCanonicalMappingViewState({
        mapping,
        mappingError,
        trackletsError,
        trackletsInitialized: mapping ? mapping.initialized : trackletsInitialized,
        evidenceAvailable: evidenceReady,
        rosterPlayerCount,
      }),
    [mapping, mappingError, trackletsError, trackletsInitialized, evidenceReady, rosterPlayerCount]
  )

  // Check if assigning/reassigning `assignDialog.track` overlaps any verified tracklet on targetPlayerId
  const overlapAgainstTarget = useMemo(() => {
    if (!assignDialog || !mapping) return []
    const targetPlayer = mapping.players.find((p) => p.player_id === assignDialog.targetPlayerId)
    if (!targetPlayer) return []
    const s1 = assignDialog.track.start_frame
    const e1 = assignDialog.track.end_frame
    return targetPlayer.associated_tracklets.filter((seg) => {
      if (seg.original_track_id === assignDialog.track.track_id) return false
      return Math.max(s1, seg.first_frame) <= Math.min(e1, seg.last_frame)
    })
  }, [assignDialog, mapping])

  const executeAssignOrReassign = async () => {
    if (!assignDialog || !jobId || submitting) return
    try {
      setSubmitting(true)
      setError(null)
      setNotice(null)
      const res = await submitIdentityReview(matchId, {
        track_id: assignDialog.track.track_id,
        job_id: jobId,
        action: assignDialog.action,
        assigned_player_id: assignDialog.targetPlayerId,
        notes: assignNotes.trim() || assignDialog.reason,
        reviewer: requireReviewerName(reviewerName),
        acknowledge_overlap: ackOverlap,
      })
      const targetName =
        mapping?.players.find((p) => p.player_id === assignDialog.targetPlayerId)?.player_name ||
        assignDialog.targetPlayerId
      setNotice(
        `${res.message || `Assigned ${assignDialog.track.tracklet_id} to ${targetName}`} • Memory status: ${
          res.identity_memory?.memory_health || mapping?.identity_memory?.memory_health || 'updated'
        }`
      )
      setAssignDialog(null)
      setAssignNotes('')
      setAckOverlap(false)
      await loadCanonicalWorkspace(unassignedOffset)
      await onReviewCommitted()
    } catch (err: any) {
      setError(err?.message || 'Failed to persist canonical player assignment.')
    } finally {
      setSubmitting(false)
    }
  }

  const handleQuickNonAssign = async (track: Tracklet, action: 'mark_unknown' | 'defer') => {
    if (!jobId || submitting) return
    try {
      setSubmitting(true)
      setError(null)
      setNotice(null)
      const res = await submitIdentityReview(matchId, {
        track_id: track.track_id,
        job_id: jobId,
        action,
        reviewer: requireReviewerName(reviewerName),
        notes: action === 'mark_unknown' ? 'Marked unknown from Canonical Mapping queue' : 'Deferred for further inspection',
      })
      setNotice(res.message || `Recorded ${action} for ${track.tracklet_id || `Track #${track.track_id}`}.`)
      await loadCanonicalWorkspace(unassignedOffset)
      await onReviewCommitted()
    } catch (err: any) {
      setError(err?.message || `Failed to mark ${action}.`)
    } finally {
      setSubmitting(false)
    }
  }

  if (!jobId) {
    return (
      <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-8 text-center text-xs text-slate-400">
        No completed CV pipeline job selected yet. Run CV processing first to inspect canonical player groups.
      </div>
    )
  }

  return (
    <div className="space-y-5">
      {/* Header & Summary Strip */}
      <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-4 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-white flex items-center gap-2">
              <UserCheck className="w-4 h-4 text-emerald-400" />
              Canonical Roster Player Mapping (Non-Destructive Grouping)
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Group fragmented Stage 9 tracklets under persistent roster-backed canonical players without altering tracking Parquets.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {completedJobs.length > 0 && (
              <select
                value={jobId}
                onChange={(e) => onSelectJob(e.target.value)}
                aria-label="CV job selector"
                className="px-2.5 py-1.5 bg-slate-950 border border-slate-800 rounded-lg text-xs text-slate-200"
              >
                {completedJobs.map((j) => (
                  <option key={j.job_id} value={j.job_id}>
                    {j.job_id} ({j.pipeline_name})
                  </option>
                ))}
              </select>
            )}
            <button
              type="button"
              disabled={generatingEvidence}
              onClick={handleGenerateEvidence}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-700 hover:border-slate-600 text-xs text-slate-200 disabled:opacity-45"
            >
              {generatingEvidence && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
              {mapping?.initialized ? 'Refresh Evidence / Memory' : 'Initialize Evidence'}
            </button>
            <button
              type="button"
              disabled={runningReconciliation || !mapping?.initialized}
              onClick={handleRunRetrospectiveReconciliation}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-sky-500/20 border border-sky-500/40 hover:bg-sky-500/30 text-xs text-sky-200 font-medium disabled:opacity-45"
            >
              {runningReconciliation && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
              Run Retrospective Reconciliation
            </button>
            <button
              type="button"
              disabled={loading}
              onClick={() => loadCanonicalWorkspace(unassignedOffset)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-700 hover:border-slate-600 text-xs text-slate-200"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
              Refresh
            </button>
          </div>
        </div>

        {/* Job, Reconciliation Run & Provenance Bar */}
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-slate-400 bg-slate-950/60 border border-slate-800/80 rounded-lg px-3 py-2 tabular-nums">
          <span>
            <strong className="text-slate-300">Job ID:</strong> <code className="text-emerald-300">{jobId}</code>
          </span>
          <span>
            <strong className="text-slate-300">Video SHA-256:</strong>{' '}
            <code className="text-slate-300">{mapping?.source_video_sha256 ? mapping.source_video_sha256.slice(0, 12) : '—'}</code>
          </span>
          <span>
            <strong className="text-slate-300">Reconciliation Run:</strong>{' '}
            <code className="text-sky-300">
              {mapping?.reconciliation_summary?.reconciliation_run_id || 'NOT_RUN'}
            </code>
            {mapping?.reconciliation_summary?.reconciliation_mode && (
              <span className="ml-1 text-slate-400">({mapping.reconciliation_summary.reconciliation_mode})</span>
            )}
          </span>
          <span>
            <strong className="text-slate-300">Reconciliation Status:</strong>{' '}
            <span className="text-slate-200">{mapping?.reconciliation_summary?.reconciliation_status || 'NOT_RUN'}</span>
          </span>
          <span>
            <strong className="text-slate-300">Last Updated:</strong>{' '}
            <span className="text-slate-300">
              {mapping?.last_updated ? new Date(mapping.last_updated).toLocaleTimeString() : '—'}
            </span>
          </span>
        </div>

        {mapping?.summary && (
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5 text-xs tabular-nums">
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5">
              <span className="text-slate-400 block">Stage 9 Tracklets</span>
              <span className="text-lg font-bold text-white">{mapping.summary.total_tracklets}</span>
              <span className="text-[10px] text-slate-500 block">
                {mapping.summary.verified_mapped_tracklets} verified ({mapping.summary.verified_tracklet_coverage_pct.toFixed(1)}%)
              </span>
            </div>
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5">
              <span className="text-slate-400 block">Canonical Players</span>
              <span className="text-lg font-bold text-emerald-300">
                {mapping.summary.unique_verified_canonical_players}
              </span>
              <span className="text-[10px] text-slate-500 block">
                verified of {mapping.summary.active_roster_players ?? 0} active roster
              </span>
            </div>
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5">
              <span className="text-slate-400 block">Unassigned Tracklets</span>
              <span className="text-lg font-bold text-amber-300">{mapping.summary.unassigned_tracklets}</span>
              <span className="text-[10px] text-slate-500 block">
                {mapping.summary.pending_identity_review_tracklets} awaiting review
              </span>
            </div>
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5">
              <span className="text-slate-400 block">Candidates Awaiting Review</span>
              <span className="text-lg font-bold text-sky-300">
                {mapping.summary.candidate_available_tracklets}
              </span>
              <span className="text-[10px] text-slate-500 block">
                {mapping.summary.reconciliation_candidate_count ?? 0} reconciliation proposal(s)
              </span>
            </div>
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5">
              <span className="text-slate-400 block">Reappearances / Multi-Trk</span>
              <span className="text-lg font-bold text-white">
                {mapping.summary.reappearance_associations_count ?? 0} / {mapping.summary.multi_tracklet_players_count ?? 0}
              </span>
              <span className="text-[10px] text-slate-500 block">
                {mapping.summary.reappearance_gaps_count ?? 0} gap(s) ({mapping.summary.reappearance_15_20s_gaps_count ?? 0} in 15–20s)
              </span>
            </div>
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5">
              <span className="text-slate-400 block">Rejected / Unknown / Mem</span>
              <span className="text-lg font-bold text-slate-200">
                {mapping.summary.rejected_tracklets} / {mapping.summary.unknown_tracklets}
              </span>
              <span className="text-[10px] text-slate-500 block">
                Memory: {mapping.identity_memory?.memory_health || 'UNINITIALIZED'}
              </span>
            </div>
          </div>
        )}

        {/* Canonical Annotated Video Sync Status Banner */}
        {analysis?.annotated_video && (
          <div
            className={`rounded-lg border px-3.5 py-2.5 text-xs flex flex-wrap items-center justify-between gap-3 ${
              analysis.annotated_video.is_outdated
                ? 'bg-amber-500/10 border-amber-500/30 text-amber-100'
                : 'bg-slate-950/70 border-slate-800 text-slate-300'
            }`}
          >
            <div className="space-y-0.5">
              <div className="font-semibold flex items-center gap-2">
                <span>
                  Annotated Video:{' '}
                  {analysis.annotated_video.available
                    ? analysis.annotated_video.is_outdated
                      ? 'Outdated — Identity Mapping Updated'
                      : 'Synced With Canonical Mapping'
                    : 'Not Rendered Yet'}
                </span>
                {analysis.annotated_video.identity_mapping_revision && (
                  <code className="text-[10px] px-1.5 py-0.5 rounded bg-slate-900 text-emerald-300">
                    rev {analysis.annotated_video.identity_mapping_revision}
                  </code>
                )}
              </div>
              {analysis.annotated_video.outdated_reason && (
                <div className="text-[11px] text-amber-200/90">{analysis.annotated_video.outdated_reason}</div>
              )}
            </div>
            <div className="flex items-center gap-2">
              {analysis.annotated_video.download_url && (
                <a
                  href={analysis.annotated_video.download_url}
                  download={analysis.annotated_video.filename}
                  className="px-2.5 py-1.5 rounded-lg border border-slate-700 hover:border-slate-600 text-slate-200"
                >
                  Download MP4
                </a>
              )}
              <button
                type="button"
                disabled={regeneratingVideo}
                onClick={handleRegenerateAnnotatedVideo}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold disabled:opacity-45"
              >
                {regeneratingVideo && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                {analysis.annotated_video.available ? 'Regenerate Canonical Video' : 'Generate Canonical Video'}
              </button>
            </div>
          </div>
        )}
      </div>

      {error && (
        <div className="bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs px-4 py-3 rounded-lg">
          {error}
        </div>
      )}
      {notice && (
        <div className="bg-emerald-500/10 border border-emerald-500/30 text-emerald-300 text-xs px-4 py-3 rounded-lg flex items-center gap-2">
          <Check className="w-4 h-4 shrink-0" />
          <span>{notice}</span>
        </div>
      )}

      {!loading && viewState === 'MATCH_OR_JOB_NOT_FOUND' && (
        <div className="bg-rose-500/10 border border-rose-500/30 rounded-xl p-5 text-xs text-rose-100 space-y-2">
          <div className="font-semibold text-sm flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />
            Match or Processing Job Not Found
          </div>
          <p className="text-rose-200/90">
            Selected match <code className="font-mono">{matchId}</code> or job <code className="font-mono">{jobId}</code> does not exist in local storage.
          </p>
          {(mappingError || trackletsError) && (
            <div className="font-mono text-[11px] bg-slate-950/70 border border-rose-500/30 rounded p-2.5 text-rose-200">
              {(mappingError || trackletsError)?.endpoint} • HTTP {(mappingError || trackletsError)?.status ?? 'ERR'} •{' '}
              {(mappingError || trackletsError)?.detail}
            </div>
          )}
        </div>
      )}

      {!loading && viewState === 'API_FAILURE' && (
        <div className="bg-rose-500/10 border border-rose-500/30 rounded-xl p-5 text-xs text-rose-100 space-y-2">
          <div className="font-semibold text-sm flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />
            Canonical Mapping Endpoint Request Failed
          </div>
          {mappingError && (
            <div className="font-mono text-[11px] bg-slate-950/70 border border-rose-500/30 rounded p-2.5 space-y-1">
              <div>Request URL: {mappingError.url || mappingError.endpoint}</div>
              <div>HTTP Status: {mappingError.status ?? 'Network Error'}</div>
              <div>Detail: {mappingError.detail}</div>
            </div>
          )}
          {mappingError?.status === 404 && !trackletsError && (
            <p className="text-amber-200/90">
              Match tracklets loaded cleanly while <code className="font-mono">/canonical-players</code> returned HTTP 404. If the backend server was started before Prompt 08/diagnostic updates, restart the FastAPI backend process so the canonical mapping route is registered.
            </p>
          )}
          {trackletsError && (
            <div className="font-mono text-[11px] bg-slate-950/70 border border-rose-500/30 rounded p-2.5 space-y-1">
              <div>Tracklets URL: {trackletsError.url || trackletsError.endpoint}</div>
              <div>HTTP Status: {trackletsError.status ?? 'Network Error'}</div>
              <div>Detail: {trackletsError.detail}</div>
            </div>
          )}
        </div>
      )}

      {!loading && viewState === 'TRACKLET_INDEX_UNINITIALIZED' && (
        <div className="bg-amber-500/10 border border-amber-500/30 rounded-xl p-5 text-xs text-amber-100 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="space-y-1">
              <div className="font-semibold text-sm">
                Tracklet Index Not Initialized for {jobId}
              </div>
              <p className="text-amber-200/90">
                {mapping?.canonical_state === 'STAGE_9_MISSING' || mapping?.stage_9_available === false
                  ? 'Stage 9 final tracking Parquet was not found for this job.'
                  : `${analysis?.total_tracklets ?? 'Stage 9'} Stage 9 tracklet(s) exist on disk, but identity/tracklets_index.json has not been generated yet.`}
              </p>
            </div>
            {mapping?.stage_9_available !== false && (
              <button
                type="button"
                disabled={generatingEvidence}
                onClick={handleGenerateEvidence}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold disabled:opacity-50"
              >
                {generatingEvidence && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                Generate Tracklet Evidence
              </button>
            )}
          </div>
        </div>
      )}

      {!loading && viewState === 'EVIDENCE_UNAVAILABLE' && (
        <div className="bg-amber-500/10 border border-amber-500/30 rounded-xl p-5 text-xs text-amber-100 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="space-y-1">
              <div className="font-semibold text-sm">
                Quality-Gated Evidence Manifest Not Initialized ({mapping?.evidence_status || 'NOT_INITIALIZED'})
              </div>
              <p className="text-amber-200/90">
                {unassignedTotal || mapping?.summary?.total_tracklets || 0} Stage 9 tracklet(s) are indexed in <code className="font-mono">tracklets_index.json</code>, so the unassigned queue below is populated, but <code className="font-mono">evidence_samples/manifest.json</code> has not been generated or is {mapping?.evidence_status || 'unavailable'}.
              </p>
              {mapping?.evidence_error && (
                <p className="text-rose-200 font-mono text-[11px]">{mapping.evidence_error}</p>
              )}
            </div>
            <button
              type="button"
              disabled={generatingEvidence}
              onClick={handleGenerateEvidence}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold disabled:opacity-50"
            >
              {generatingEvidence && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
              Generate / Refresh Tracklet Evidence
            </button>
          </div>
        </div>
      )}

      {!loading && viewState === 'ROSTER_EMPTY' && (
        <div className="bg-sky-500/10 border border-sky-500/30 rounded-xl p-4 text-xs text-sky-100 flex flex-wrap items-center justify-between gap-3">
          <div className="space-y-1">
            <div className="font-semibold text-sm">
              Roster Empty (0 Active Players Registered)
            </div>
            <p className="text-sky-200/90">
              Tracking and tracklet evidence ({unassignedTotal} unassigned tracklets) are ready, independent of the match roster. Add genuine roster players first so human-verified assignments map to real players.
            </p>
          </div>
          <Link
            to={`/matches/${matchId}/roster`}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold shrink-0"
          >
            Open Match Roster
          </Link>
        </div>
      )}

      {!loading && viewState === 'NO_CANONICAL_ASSIGNMENTS' && (
        <div className="bg-slate-900/70 border border-slate-700 rounded-xl p-4 text-xs text-slate-200 flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="font-semibold">Canonical Mapping Ready — No Verified Assignments Yet</div>
            <p className="text-slate-400 mt-0.5">
              {rosterPlayerCount} roster player(s) and {unassignedTotal} unassigned tracklet(s) are ready. Inspect crops in the queue below to submit human-verified assignments.
            </p>
          </div>
          <button
            type="button"
            disabled={generatingEvidence}
            onClick={handleGenerateEvidence}
            className="px-3 py-1.5 rounded-lg border border-slate-700 hover:border-slate-600 text-xs text-slate-200"
          >
            {generatingEvidence ? 'Refreshing...' : 'Refresh Evidence'}
          </button>
        </div>
      )}

      {/* Main 3-Panel Layout: Teams & Roster Players | Selected Player Timeline | Unassigned Queue */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        {/* Left: Roster Overview Grouped by Team (4 cols) */}
        <section className="xl:col-span-4 bg-slate-900/60 border border-slate-800 rounded-xl p-4 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-white flex items-center gap-1.5">
              <Users className="w-4 h-4 text-emerald-400" />
              Roster Players by Team
            </h3>
            <Link
              to={`/matches/${matchId}/roster`}
              className="text-xs text-emerald-400 hover:underline font-medium"
            >
              + Manage Roster
            </Link>
          </div>

          {rosterPlayerCount === 0 || (mapping && mapping.players.length === 0) ? (
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-4 text-xs text-slate-300 space-y-2">
              <div className="font-semibold text-white">No Active Roster Players Registered Yet</div>
              <p className="text-slate-400">
                {mapping?.teams?.length
                  ? `Teams (${mapping.teams.map((t) => t.team_name).join(' vs ')}) exist in local storage, `
                  : roster?.teams?.length
                  ? `Teams (${roster.teams.map((t) => t.team_name).join(' vs ')}) exist in local storage, `
                  : 'No teams or '}
                but no individual players have been enrolled yet. Add real match roster players on the Roster page to begin canonical mapping.
              </p>
              <Link
                to={`/matches/${matchId}/roster`}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold"
              >
                Open Match Roster
              </Link>
            </div>
          ) : (
            <div className="space-y-4 max-h-[680px] overflow-y-auto pr-1">
              {(mapping?.teams || []).map((team) => (
                <div key={team.team_id} className="space-y-2">
                  <div className="flex items-center justify-between text-xs border-b border-slate-800 pb-1">
                    <span className="font-semibold text-slate-200">{team.team_name}</span>
                    <span className="text-[11px] text-slate-500 tabular-nums">
                      {team.players.length} player(s)
                    </span>
                  </div>
                  {team.players.length === 0 ? (
                    <div className="text-[11px] text-slate-500 px-2 py-1">No active players on {team.team_name}.</div>
                  ) : (
                    team.players.map((p) => {
                      const selected = p.player_id === selectedPlayerId
                      return (
                        <button
                          key={p.player_id}
                          type="button"
                          onClick={() => setSelectedPlayerId(p.player_id)}
                          className={`w-full text-left p-3 rounded-lg border transition-colors space-y-1 text-xs ${
                            selected
                              ? 'bg-emerald-500/10 border-emerald-500/40'
                              : 'bg-slate-950/60 border-slate-800 hover:border-slate-700'
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-semibold text-white">
                              {p.player_name} {p.jersey_number ? `#${p.jersey_number}` : ''}
                            </span>
                            <StatusBadge status={p.identity_mapping_status} />
                          </div>
                          <div className="text-[11px] text-slate-400 flex flex-wrap gap-x-3 tabular-nums">
                            <span className="font-mono">{p.player_id}</span>
                            <span>Tracklets: <strong className="text-slate-200">{p.associated_tracklets_count}</strong></span>
                            <span>
                              Obs: <strong className="text-slate-200">{p.observed_player_duration_s != null ? `${p.observed_player_duration_s.toFixed(1)}s` : `${p.total_unique_observed_frames}fr`}</strong>
                            </span>
                          </div>
                          <div className="text-[10px] text-slate-500 flex items-center justify-between">
                            <span>
                              Refs: {p.eligible_reference_count} eligible / {p.reference_photo_count} photo(s)
                            </span>
                            {p.associated_original_track_ids.length > 0 && (
                              <span className="text-emerald-300 font-mono">
                                [{p.associated_original_track_ids.join(', ')}]
                              </span>
                            )}
                          </div>
                        </button>
                      )
                    })
                  )}
                </div>
              ))}
            </div>
          )}
        </section>

        {/* Center + Right: Selected Canonical Player Detail & Unassigned Queue (8 cols) */}
        <div className="xl:col-span-8 space-y-5">
          {/* Canonical Player Detail & Chronological Timeline */}
          <section className="bg-slate-900/60 border border-slate-800 rounded-xl p-4 space-y-4">
            {!selectedPlayer ? (
              <div className="text-xs text-slate-400 py-6 text-center">
                Select an active roster player on the left to inspect verified associated tracklets and reappearance segment gaps.
              </div>
            ) : (
              <>
                <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-800 pb-3">
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <h3 className="text-base font-bold text-white">
                        {selectedPlayer.player_name} {selectedPlayer.jersey_number ? `#${selectedPlayer.jersey_number}` : ''}
                      </h3>
                      <StatusBadge status={selectedPlayer.identity_mapping_status} />
                    </div>
                    <p className="text-xs text-slate-400 mt-0.5">
                      {selectedPlayer.team_name} • <code className="text-slate-300">{selectedPlayer.player_id}</code> •{' '}
                      Refs: {selectedPlayer.eligible_reference_count} Swin6 eligible / {selectedPlayer.reference_photo_count} photo(s)
                    </p>
                  </div>
                  <div className="bg-slate-950/80 border border-slate-800 rounded-lg px-3 py-2 text-xs text-emerald-300 font-mono">
                    {selectedPlayer.summary_line}
                  </div>
                </div>

                {selectedPlayer.associated_tracklets.length === 0 ? (
                  <div className="bg-slate-950/60 border border-slate-800 rounded-lg p-4 text-xs text-slate-400">
                    No tracklets verified for <strong>{selectedPlayer.player_name}</strong> yet. Select an unassigned tracklet below to inspect its crops and manually map it.
                  </div>
                ) : (
                  <div className="space-y-2.5">
                    {selectedPlayer.associated_tracklets.map((seg, idx) => {
                      const nextGap = selectedPlayer.observed_segment_gaps[idx]
                      return (
                        <React.Fragment key={seg.tracklet_id}>
                          <div className="bg-slate-950/75 border border-slate-800 rounded-lg p-3 flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs">
                            <div className="flex items-start gap-3">
                              {seg.crops?.[0]?.url && (
                                <img
                                  src={seg.crops[0].url}
                                  loading="lazy"
                                  alt={`${seg.tracklet_id} crop`}
                                  className="w-12 h-16 object-contain rounded bg-slate-900 border border-slate-800 shrink-0"
                                />
                              )}
                              <div className="space-y-1">
                                <div className="flex flex-wrap items-center gap-2">
                                  <span className="font-semibold text-white">
                                    Tracklet #{seg.original_track_id} ({seg.tracklet_id})
                                  </span>
                                  <StatusBadge status={seg.canonical_source || seg.lifecycle_state} />
                                </div>
                                <div className="text-slate-300 tabular-nums">
                                  {formatVideoTimestamp(seg.first_timestamp_s, seg.first_frame)} –{' '}
                                  {formatVideoTimestamp(seg.last_timestamp_s, seg.last_frame)} •{' '}
                                  Frames {seg.first_frame}–{seg.last_frame} ({seg.observed_duration_s != null ? `${seg.observed_duration_s.toFixed(1)}s` : `${seg.unique_observed_frames}fr`})
                                </div>
                                <div className="text-[11px] text-slate-400 tabular-nums">
                                  Genuine detections: <strong>{seg.genuine_observation_count}</strong> •{' '}
                                  Appearance: <strong>{seg.appearance_status}</strong> •{' '}
                                  Review: <code className="text-slate-300">{seg.review_id}</code> ({seg.reviewer})
                                </div>
                                {seg.evidence_warnings?.length > 0 && (
                                  <div className="text-[10px] text-amber-300">
                                    Warnings: {seg.evidence_warnings.join(' • ')}
                                  </div>
                                )}
                              </div>
                            </div>

                            {mapping && mapping.players.length > 1 && (
                              <button
                                type="button"
                                onClick={() => {
                                  const alt = mapping.players.find((p) => p.player_id !== selectedPlayer.player_id)
                                  if (!alt) return
                                  setAssignDialog({
                                    track: {
                                      track_id: seg.original_track_id,
                                      tracklet_id: seg.tracklet_id,
                                      start_frame: seg.first_frame,
                                      end_frame: seg.last_frame,
                                      first_timestamp_s: seg.first_timestamp_s,
                                      last_timestamp_s: seg.last_timestamp_s,
                                      appearance_status: seg.appearance_status,
                                      crops: seg.crops,
                                    },
                                    action: 'reassign',
                                    targetPlayerId: alt.player_id,
                                    reason: `Reassigned from ${selectedPlayer.player_name} inside Canonical Player Mapping`,
                                  })
                                  setAssignNotes('')
                                  setAckOverlap(false)
                                }}
                                className="px-2.5 py-1.5 rounded border border-slate-700 hover:border-slate-600 text-[11px] text-slate-200 shrink-0"
                              >
                                Reassign
                              </button>
                            )}
                          </div>

                          {nextGap && (
                            <div className="flex items-center gap-2 px-3 py-1.5 text-[11px] text-slate-400 bg-slate-900/40 border border-dashed border-slate-800 rounded">
                              <Clock className="w-3.5 h-3.5 text-sky-400 shrink-0" />
                              <span className="tabular-nums">
                                <strong className={nextGap.overlaps ? 'text-rose-300' : 'text-sky-300'}>
                                  {nextGap.overlaps
                                    ? `Overlap: ${Math.abs(nextGap.gap_frames)} frames`
                                    : `+${nextGap.gap_seconds != null ? `${nextGap.gap_seconds.toFixed(2)}s` : `${nextGap.gap_frames}fr`} observed segment gap`}
                                </strong>{' '}
                                ({nextGap.gap_label} • frames {nextGap.from_end_frame} → {nextGap.to_start_frame}) —{' '}
                                {nextGap.note}
                              </span>
                            </div>
                          )}
                        </React.Fragment>
                      )
                    })}
                  </div>
                )}
                {selectedPlayerDetail && selectedPlayerDetail.review_history.length > 0 && (
                  <div className="pt-2 border-t border-slate-800 space-y-1.5">
                    <div className="text-[11px] font-semibold text-slate-300">
                      Human Verification Provenance ({selectedPlayerDetail.review_history.length} event(s))
                    </div>
                    <div className="max-h-28 overflow-y-auto space-y-1 text-[11px] text-slate-400">
                      {selectedPlayerDetail.review_history.slice(0, 6).map((ev, evIdx) => (
                        <div key={ev.review_id || `rev_${evIdx}`} className="flex flex-wrap items-center justify-between gap-2 bg-slate-950/60 border border-slate-800 rounded px-2.5 py-1">
                          <span>
                            <strong className="text-slate-200">{ev.action}</strong> on{' '}
                            <code className="text-emerald-300">{ev.tracklet_id}</code> by {ev.reviewer}
                          </span>
                          <span className="text-[10px] text-slate-500 font-mono">
                            {new Date(ev.timestamp).toLocaleString()}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </>
            )}
          </section>

          {/* Unassigned Tracklet Queue & Inspection */}
          <section className="bg-slate-900/60 border border-slate-800 rounded-xl p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-white flex items-center gap-1.5">
                  <Layers className="w-4 h-4 text-amber-400" />
                  Unassigned Tracklets Queue ({unassignedTotal})
                </h3>
                <p className="text-[11px] text-slate-400">
                  Tracklets without a verified canonical player mapping. Inspect crops before assigning, marking unknown, or deferring.
                </p>
              </div>
              {unassignedTotal > 0 && (
                <div className="text-[11px] text-slate-400 tabular-nums">
                  Showing {pagination.startRecord}–{pagination.endRecord} of {pagination.total}
                </div>
              )}
            </div>

            {queueLoading && unassigned.length === 0 ? (
              <div className="py-8 flex items-center justify-center gap-2 text-xs text-slate-400">
                <Loader2 className="w-4 h-4 animate-spin text-emerald-400" />
                Loading unassigned tracklets...
              </div>
            ) : unassigned.length === 0 ? (
              <div className="bg-slate-950/60 border border-slate-800 rounded-lg p-4 text-xs text-slate-400">
                {trackletsError
                  ? `Unable to load unassigned tracklets queue (${trackletsError.status ?? 'error'}: ${trackletsError.detail}).`
                  : trackletsInitialized
                  ? 'All initialized tracklets currently hold a verified canonical player mapping.'
                  : 'Tracklet index not initialized yet. Use Generate Tracklet Evidence above to extract Stage 9 tracklets.'}
              </div>
            ) : (
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                {/* Paginated List */}
                <div className="space-y-2">
                  <div className="space-y-1.5 max-h-[380px] overflow-y-auto pr-1">
                    {unassigned.map((t) => {
                      const active = t.track_id === selectedTrackletId
                      return (
                        <button
                          key={t.track_id}
                          type="button"
                          onClick={() => setSelectedTrackletId(t.track_id)}
                          className={`w-full text-left p-2.5 rounded-lg border text-xs transition-colors flex items-center justify-between gap-2 ${
                            active
                              ? 'bg-emerald-500/10 border-emerald-500/40'
                              : 'bg-slate-950/60 border-slate-800 hover:border-slate-700'
                          }`}
                        >
                          <div className="min-w-0 space-y-0.5">
                            <div className="font-semibold text-white tabular-nums flex items-center gap-2">
                              <span>{t.tracklet_id || `#${t.track_id}`}</span>
                              <StatusBadge status={t.lifecycle_state || t.human_review_status} />
                            </div>
                            <div className="text-[11px] text-slate-400 tabular-nums">
                              Frames {t.start_frame}–{t.end_frame} ({t.duration_seconds.toFixed(1)}s) •{' '}
                              {t.embedding_quality || 'unknown'}
                            </div>
                          </div>
                          {t.crops?.[0]?.url && (
                            <img
                              src={t.crops[0].url}
                              loading="lazy"
                              alt=""
                              className="w-9 h-12 object-contain rounded bg-slate-900 border border-slate-800 shrink-0"
                            />
                          )}
                        </button>
                      )
                    })}
                  </div>

                  {pagination.totalPages > 1 && (
                    <div className="flex items-center justify-between pt-2 border-t border-slate-800 text-[11px] text-slate-300">
                      <span className="tabular-nums">
                        Page {pagination.currentPage} / {pagination.totalPages}
                      </span>
                      <div className="flex items-center gap-1">
                        <button
                          type="button"
                          disabled={!pagination.hasPrev}
                          onClick={() => setUnassignedOffset(Math.max(0, unassignedOffset - DEFAULT_TRACKLET_PAGE_SIZE))}
                          className="p-1 rounded border border-slate-800 bg-slate-950 disabled:opacity-40"
                          aria-label="Previous unassigned tracklets page"
                        >
                          <ChevronLeft className="w-3.5 h-3.5" />
                        </button>
                        <button
                          type="button"
                          disabled={!pagination.hasNext}
                          onClick={() => setUnassignedOffset(unassignedOffset + DEFAULT_TRACKLET_PAGE_SIZE)}
                          className="p-1 rounded border border-slate-800 bg-slate-950 disabled:opacity-40"
                          aria-label="Next unassigned tracklets page"
                        >
                          <ChevronRight className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                  )}
                </div>

                {/* Selected Unassigned Tracklet Evidence & Actions */}
                {selectedUnassignedTrack ? (
                  <div className="bg-slate-950/75 border border-slate-800 rounded-xl p-3.5 space-y-3 text-xs">
                    <div className="flex items-center justify-between gap-2">
                      <div>
                        <h4 className="font-semibold text-white">
                          Inspect {selectedUnassignedTrack.tracklet_id || `Track #${selectedUnassignedTrack.track_id}`}
                        </h4>
                        <p className="text-[11px] text-slate-400 tabular-nums">
                          {formatVideoTimestamp(selectedUnassignedTrack.first_timestamp_s, selectedUnassignedTrack.start_frame)} –{' '}
                          {formatVideoTimestamp(selectedUnassignedTrack.last_timestamp_s, selectedUnassignedTrack.end_frame)} •{' '}
                          Swin6 valid: {selectedUnassignedTrack.valid_embedding_count ?? 0}
                        </p>
                      </div>
                      <StatusBadge status={selectedUnassignedTrack.lifecycle_state || selectedUnassignedTrack.human_review_status} />
                    </div>

                    {selectedUnassignedTrack.crops && selectedUnassignedTrack.crops.length > 0 ? (
                      <div className="grid grid-cols-3 gap-2">
                        {selectedUnassignedTrack.crops.slice(0, 6).map((crp) => (
                          <div key={crp.crop_id} className="bg-slate-900 border border-slate-800 rounded p-1 text-[10px]">
                            {crp.url ? (
                              <img
                                src={crp.url}
                                loading="lazy"
                                alt={`${crp.slot} f${crp.frame_id}`}
                                className="w-full h-24 object-contain rounded"
                              />
                            ) : (
                              <div className="h-24 flex items-center justify-center text-slate-500">No crop</div>
                            )}
                            <div className="flex justify-between text-slate-400 mt-1 tabular-nums">
                              <span className="uppercase">{crp.slot}</span>
                              <span>f{crp.frame_id}</span>
                            </div>
                          </div>
                        ))}
                      </div>
                    ) : (
                      <div className="bg-slate-900/60 border border-slate-800 rounded p-3 text-[11px] text-slate-400">
                        No representative crops stored for this tracklet.
                      </div>
                    )}

                    {/* Candidate Player Suggestions (Reconciliation / Static Reference) */}
                    {(() => {
                      const trkKey = selectedUnassignedTrack.tracklet_id || ''
                      const recCands = recCandidatesByTrk[trkKey] || []
                      const staticCands = selectedUnassignedTrack.candidates || []
                      if (recCands.length === 0 && staticCands.length === 0) return null
                      return (
                        <div className="bg-slate-900/70 border border-sky-500/30 rounded-lg p-2.5 space-y-2">
                          <div className="text-[11px] font-semibold text-sky-300">
                            Unverified Identity Proposals ({recCands.length + staticCands.length})
                          </div>
                          {recCands.slice(0, 2).map((rc) => {
                            const cr = rc.canonical_resolution
                            const resolvedPid = rc.target_player_id || cr?.resolved_player_id || null
                            const resolvedName =
                              rc.target_player_name ||
                              cr?.resolved_player_name ||
                              rc.target_tracklet_id ||
                              'Candidate'
                            const eligibleAssign = Boolean(
                              resolvedPid && (rc.candidate_type === 'PLAYER_REAPPEARANCE_CANDIDATE' || cr?.eligible_for_canonical_assignment)
                            )
                            return (
                              <div
                                key={rc.candidate_id}
                                className="flex flex-wrap items-center justify-between gap-2 bg-slate-950/70 border border-slate-800 rounded p-2 text-[11px]"
                              >
                                <div>
                                  <span className="font-semibold text-white">{resolvedName}</span>{' '}
                                  <span className="text-slate-400">
                                    • sim={rc.appearance_similarity.toFixed(3)}
                                    {rc.temporal_gap_seconds != null ? ` • gap=${rc.temporal_gap_seconds.toFixed(1)}s` : ''}
                                  </span>
                                  <span className="block text-[10px] text-slate-500">{rc.candidate_type}</span>
                                </div>
                                <div className="flex items-center gap-1.5">
                                  {eligibleAssign && resolvedPid && (
                                    <button
                                      type="button"
                                      disabled={submitting}
                                      onClick={() => {
                                        setAssignDialog({
                                          track: {
                                            track_id: selectedUnassignedTrack.track_id,
                                            tracklet_id: selectedUnassignedTrack.tracklet_id,
                                            start_frame: selectedUnassignedTrack.start_frame,
                                            end_frame: selectedUnassignedTrack.end_frame,
                                            first_timestamp_s: selectedUnassignedTrack.first_timestamp_s,
                                            last_timestamp_s: selectedUnassignedTrack.last_timestamp_s,
                                            appearance_status: selectedUnassignedTrack.embedding_quality || undefined,
                                            crops: selectedUnassignedTrack.crops,
                                          },
                                          action: 'manual_assign',
                                          targetPlayerId: resolvedPid,
                                          reason: `Approved reconciliation proposal ${rc.candidate_id} (sim=${rc.appearance_similarity.toFixed(3)})`,
                                        })
                                        setAssignNotes('')
                                        setAckOverlap(false)
                                      }}
                                      className="px-2 py-1 rounded bg-emerald-500/20 border border-emerald-500/40 text-emerald-300 font-semibold"
                                    >
                                      Assign
                                    </button>
                                  )}
                                  <button
                                    type="button"
                                    disabled={submitting}
                                    onClick={async () => {
                                      if (!jobId || submitting) return
                                      try {
                                        setSubmitting(true)
                                        await submitIdentityReview(matchId, {
                                          track_id: selectedUnassignedTrack.track_id,
                                          job_id: jobId,
                                          action: 'reject',
                                          candidate_id: rc.candidate_id,
                                          assigned_player_id: resolvedPid || undefined,
                                          reviewer: requireReviewerName(reviewerName),
                                          notes: `Rejected proposal ${rc.candidate_id}`,
                                        })
                                        setNotice(`Rejected candidate ${rc.candidate_id} (cannot-link recorded).`)
                                        await loadCanonicalWorkspace(unassignedOffset)
                                        await onReviewCommitted()
                                      } catch (err: any) {
                                        setError(err?.message || 'Failed to reject candidate.')
                                      } finally {
                                        setSubmitting(false)
                                      }
                                    }}
                                    className="px-2 py-1 rounded bg-rose-500/10 border border-rose-500/30 text-rose-300"
                                  >
                                    Reject
                                  </button>
                                </div>
                              </div>
                            )
                          })}
                        </div>
                      )
                    })()}

                    <div className="flex flex-wrap items-center gap-2 pt-1">
                      <button
                        type="button"
                        disabled={submitting || !mapping?.players?.length}
                        onClick={() => {
                          const targetId = selectedPlayer?.player_id || mapping?.players?.[0]?.player_id || ''
                          if (!targetId) return
                          setAssignDialog({
                            track: {
                              track_id: selectedUnassignedTrack.track_id,
                              tracklet_id: selectedUnassignedTrack.tracklet_id,
                              start_frame: selectedUnassignedTrack.start_frame,
                              end_frame: selectedUnassignedTrack.end_frame,
                              first_timestamp_s: selectedUnassignedTrack.first_timestamp_s,
                              last_timestamp_s: selectedUnassignedTrack.last_timestamp_s,
                              appearance_status: selectedUnassignedTrack.embedding_quality || undefined,
                              crops: selectedUnassignedTrack.crops,
                            },
                            action: 'manual_assign',
                            targetPlayerId: targetId,
                            reason: `Manual canonical mapping from unassigned tracklet queue`,
                          })
                          setAssignNotes('')
                          setAckOverlap(false)
                        }}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold disabled:opacity-45"
                      >
                        <UserPlus className="w-3.5 h-3.5" />
                        {selectedPlayer
                          ? `Assign to ${selectedPlayer.player_name}`
                          : 'Assign to Roster Player'}
                      </button>

                      <button
                        type="button"
                        disabled={submitting}
                        onClick={() => handleQuickNonAssign(selectedUnassignedTrack, 'mark_unknown')}
                        className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-amber-500/10 border border-amber-500/30 text-amber-300 hover:bg-amber-500/20 disabled:opacity-45"
                      >
                        <HelpCircle className="w-3.5 h-3.5" />
                        Unknown
                      </button>

                      <button
                        type="button"
                        disabled={submitting}
                        onClick={() => handleQuickNonAssign(selectedUnassignedTrack, 'defer')}
                        className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-slate-700 text-slate-300 hover:border-slate-600 disabled:opacity-45"
                      >
                        <Clock className="w-3.5 h-3.5" />
                        Defer
                      </button>
                    </div>
                  </div>
                ) : null}
              </div>
            )}
          </section>
        </div>
      </div>

      {/* Explicit Confirmation Modal for Canonical Manual Assign / Reassign */}
      {assignDialog && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4" role="dialog" aria-modal="true">
          <div className="bg-slate-900 border border-slate-800 rounded-xl w-full max-w-lg shadow-2xl p-5 space-y-4 text-xs">
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <div className="font-semibold text-sm text-white flex items-center gap-2">
                <ShieldCheck className="w-4 h-4 text-emerald-400" />
                {assignDialog.action === 'reassign' ? 'Confirm Canonical Reassignment' : 'Confirm Canonical Player Assignment'}
              </div>
              <button
                type="button"
                onClick={() => setAssignDialog(null)}
                className="p-1 text-slate-400 hover:text-white"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3 space-y-1.5">
              <div className="flex items-center gap-2 text-white font-semibold">
                <span>{assignDialog.track.tracklet_id || `Track #${assignDialog.track.track_id}`}</span>
                <ArrowRight className="w-3.5 h-3.5 text-emerald-400" />
                <span className="text-emerald-300">
                  {mapping?.players.find((p) => p.player_id === assignDialog.targetPlayerId)?.player_name}
                </span>
              </div>
              <p className="text-slate-400">
                Action: <code>{assignDialog.action}</code> • Frames {assignDialog.track.start_frame}–{assignDialog.track.end_frame} •
                Preserves Stage 9 tracklet ID &amp; refreshes PlayerIdentityMemory cleanly.
              </p>
            </div>

            <label className="block space-y-1">
              <span className="text-slate-300 font-medium">Target Roster Player *</span>
              <select
                value={assignDialog.targetPlayerId}
                onChange={(e) => setAssignDialog({ ...assignDialog, targetPlayerId: e.target.value })}
                className="w-full px-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-xs text-white"
              >
                {(roster?.players || [])
                  .filter((p) => p.status === 'active')
                  .map((p) => {
                    const team = roster?.teams.find((t) => t.team_id === p.team_id)
                    return (
                      <option key={p.player_id} value={p.player_id}>
                        {p.player_name} {p.jersey_number ? `(#${p.jersey_number})` : ''} — {team?.team_name || p.team_id}
                      </option>
                    )
                  })}
              </select>
            </label>

            {overlapAgainstTarget.length > 0 && (
              <div className="bg-rose-500/10 border border-rose-500/30 rounded-lg p-3 space-y-2 text-rose-200">
                <div className="font-semibold flex items-center gap-1.5">
                  <AlertTriangle className="w-4 h-4 text-rose-400" />
                  Temporal Overlap Warning
                </div>
                <p>
                  This tracklet overlaps in frames with{' '}
                  {overlapAgainstTarget.map((o) => `${o.tracklet_id} (${o.first_frame}–${o.last_frame})`).join(', ')} already
                  assigned to this player. The backend blocks overlapping assignments unless explicitly acknowledged.
                </p>
                <label className="flex items-center gap-2 cursor-pointer text-rose-100">
                  <input
                    type="checkbox"
                    checked={ackOverlap}
                    onChange={(e) => setAckOverlap(e.target.checked)}
                    className="accent-rose-500"
                  />
                  Acknowledge frame overlap for this assignment
                </label>
              </div>
            )}

            <label className="block space-y-1">
              <span className="text-slate-300 font-medium">Operator Verification Note</span>
              <input
                type="text"
                value={assignNotes}
                onChange={(e) => setAssignNotes(e.target.value)}
                placeholder={assignDialog.reason}
                className="w-full px-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-xs text-white"
              />
            </label>

            <div className="flex justify-end gap-2.5 pt-2 border-t border-slate-800">
              <button
                type="button"
                onClick={() => setAssignDialog(null)}
                className="px-3.5 py-1.5 rounded-lg border border-slate-700 text-slate-300"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={submitting || (overlapAgainstTarget.length > 0 && !ackOverlap)}
                onClick={executeAssignOrReassign}
                className="px-4 py-1.5 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold disabled:opacity-45"
              >
                {submitting ? 'Saving...' : assignDialog.action === 'reassign' ? 'Confirm Reassignment' : 'Confirm Manual Assignment'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

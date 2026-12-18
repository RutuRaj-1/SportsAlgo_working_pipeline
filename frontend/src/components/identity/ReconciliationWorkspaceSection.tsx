// frontend/src/components/identity/ReconciliationWorkspaceSection.tsx
import { requireReviewerName } from '../../lib/reviewerName'
import React, { useCallback, useEffect, useState } from 'react'
import type {
  ContactSheetPageRecord,
  ContextSnapshotRecord,
  HumanReviewAction,
  IdentityMemorySummary,
  PlayerRecord,
  ProcessingJob,
  ReconciliationCandidate,
  ReconciliationCandidateDetailResponse,
  ReconciliationRunRequest,
  ReconciliationStatusResponse,
  RosterManifest,
  TrackletEvidenceRecord,
} from '@/types'
import {
  fetchContextSnapshots,
  fetchEvidenceContactSheets,
  fetchEvidenceSamples,
  fetchIdentityMemorySummary,
  fetchReconciliationCandidateDetail,
  fetchReconciliationCandidates,
  fetchReconciliationStatus,
  runJobReconciliation,
  submitIdentityReview,
} from '@/services/api'
import {
  DEFAULT_RECONCILIATION_PAGE_SIZE,
  resolveReconciliationViewState,
} from '@/lib/reconciliationState'
import { ReconciliationOverviewPanel } from './ReconciliationOverviewPanel'
import { CandidateReviewTable } from './CandidateReviewTable'
import { CandidateComparisonPanel } from './CandidateComparisonPanel'

interface ReconciliationWorkspaceSectionProps {
  matchId: string
  matchName: string
  jobId: string | null
  completedJobs: ProcessingJob[]
  roster: RosterManifest | null
  reviewerName: string
  onSelectJob: (jobId: string) => void
  onReviewCommitted: () => Promise<void> | void
}

export const ReconciliationWorkspaceSection: React.FC<ReconciliationWorkspaceSectionProps> = ({
  matchId,
  matchName,
  jobId,
  completedJobs,
  roster,
  reviewerName,
  onSelectJob,
  onReviewCommitted,
}) => {
  const [memorySummary, setMemorySummary] = useState<IdentityMemorySummary | null>(null)
  const [status, setStatus] = useState<ReconciliationStatusResponse | null>(null)
  const [candidates, setCandidates] = useState<ReconciliationCandidate[]>([])
  const [total, setTotal] = useState(0)
  const [offset, setOffset] = useState(0)
  const [limit] = useState(DEFAULT_RECONCILIATION_PAGE_SIZE)

  // Filters
  const [trackletFilter, setTrackletFilter] = useState('')
  const [candidateTypeFilter, setCandidateTypeFilter] = useState('all')
  const [reviewStatusFilter, setReviewStatusFilter] = useState('all')
  const [eligibleOnly, setEligibleOnly] = useState(false)
  const [hasConflictFilter, setHasConflictFilter] = useState('all')

  const [loadingList, setLoadingList] = useState(false)
  const [listError, setListError] = useState<string | null>(null)
  const [running, setRunning] = useState(false)
  const [runMessage, setRunMessage] = useState<string | null>(null)

  // Selected Candidate & Evidence Comparison State
  const [selectedCandidateId, setSelectedCandidateId] = useState<string | null>(null)
  const [detail, setDetail] = useState<ReconciliationCandidateDetailResponse | null>(null)
  const [loadingDetail, setLoadingDetail] = useState(false)
  const [detailError, setDetailError] = useState<string | null>(null)

  const [evidenceLoading, setEvidenceLoading] = useState(false)
  const [queryTrackEvidence, setQueryTrackEvidence] = useState<TrackletEvidenceRecord | null>(null)
  const [targetTrackEvidence, setTargetTrackEvidence] = useState<TrackletEvidenceRecord | null>(null)

  const [contextSnapshots, setContextSnapshots] = useState<ContextSnapshotRecord[]>([])
  const [contextSnapshotsLoading, setContextSnapshotsLoading] = useState(false)

  const [contactSheets, setContactSheets] = useState<ContactSheetPageRecord[]>([])
  const [contactSheetsTotal, setContactSheetsTotal] = useState(0)
  const [contactSheetsLoading, setContactSheetsLoading] = useState(false)

  const [submittingReview, setSubmittingReview] = useState(false)
  const [reviewError, setReviewError] = useState<string | null>(null)
  const [reviewSuccess, setReviewSuccess] = useState<string | null>(null)

  const activePlayers: PlayerRecord[] = (roster?.players || []).filter((p) => p.status === 'active')

  const loadWorkspaceData = useCallback(async () => {
    if (!matchId || !jobId) {
      setStatus(null)
      setCandidates([])
      setTotal(0)
      return
    }
    try {
      setLoadingList(true)
      setListError(null)
      const [memRes, statusRes] = await Promise.all([
        fetchIdentityMemorySummary(matchId),
        fetchReconciliationStatus(matchId, jobId),
      ])
      setMemorySummary(memRes)
      setStatus(statusRes)

      if (!statusRes.initialized || statusRes.run_health === 'CORRUPT') {
        setCandidates([])
        setTotal(0)
        setSelectedCandidateId(null)
        setDetail(null)
        return
      }

      const listRes = await fetchReconciliationCandidates(matchId, jobId, {
        run_id: statusRes.reconciliation_run_id || undefined,
        tracklet_id: trackletFilter.trim() || undefined,
        candidate_type: candidateTypeFilter !== 'all' ? candidateTypeFilter : undefined,
        review_status: reviewStatusFilter !== 'all' ? reviewStatusFilter : undefined,
        eligible_only: eligibleOnly ? true : undefined,
        has_conflict: hasConflictFilter === 'true' ? true : hasConflictFilter === 'false' ? false : undefined,
        limit,
        offset,
      })

      const rows = listRes.candidates || []
      setCandidates(rows)
      setTotal(listRes.total ?? rows.length)
      setSelectedCandidateId((prev) => {
        if (prev && rows.some((r) => r.candidate_id === prev)) return prev
        return rows[0]?.candidate_id ?? null
      })
    } catch (err: any) {
      setListError(err?.message || 'Failed to load reconciliation status or candidate queue.')
    } finally {
      setLoadingList(false)
    }
  }, [
    matchId,
    jobId,
    trackletFilter,
    candidateTypeFilter,
    reviewStatusFilter,
    eligibleOnly,
    hasConflictFilter,
    limit,
    offset,
  ])

  useEffect(() => {
    setOffset(0)
    setSelectedCandidateId(null)
    setDetail(null)
    setContextSnapshots([])
    setContactSheets([])
  }, [matchId, jobId])

  useEffect(() => {
    loadWorkspaceData()
  }, [loadWorkspaceData])

  // Load Context Snapshots once per (matchId, jobId) when needed
  useEffect(() => {
    if (!matchId || !jobId) return
    let cancelled = false
    setContextSnapshotsLoading(true)
    fetchContextSnapshots(matchId, jobId)
      .then((res) => {
        if (!cancelled) setContextSnapshots(res.snapshots || [])
      })
      .catch(() => {
        if (!cancelled) setContextSnapshots([])
      })
      .finally(() => {
        if (!cancelled) setContextSnapshotsLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [matchId, jobId])

  const loadSelectedCandidateDetail = useCallback(async () => {
    if (!matchId || !jobId || !selectedCandidateId) {
      setDetail(null)
      setQueryTrackEvidence(null)
      setTargetTrackEvidence(null)
      return
    }
    try {
      setLoadingDetail(true)
      setDetailError(null)
      setReviewError(null)
      const det = await fetchReconciliationCandidateDetail(
        matchId,
        jobId,
        selectedCandidateId,
        status?.reconciliation_run_id || undefined
      )
      setDetail(det)

      // Fetch Query Tracklet & Candidate Tracklet Prompt 03 Evidence Crops cleanly in parallel
      const cand = det.candidate
      const qTrk = cand.source_tracklet_id
      const targetTrkIds = Array.from(
        new Set(
          (cand.prototype_comparisons || [])
            .filter((p) => p.collection !== 'STATIC_REFERENCE' && p.source_tracklet_id)
            .map((p) => p.source_tracklet_id as string)
        )
      )
      const primaryTargetTrk = cand.target_tracklet_id || targetTrkIds[0] || null

      setEvidenceLoading(true)
      const [qEvRes, tEvRes] = await Promise.all([
        fetchEvidenceSamples(matchId, jobId, { tracklet_id: qTrk, limit: 10 }).catch(() => null),
        primaryTargetTrk
          ? fetchEvidenceSamples(matchId, jobId, { tracklet_id: primaryTargetTrk, limit: 10 }).catch(() => null)
          : Promise.resolve(null),
      ])
      setQueryTrackEvidence(qEvRes?.tracklets?.[0] ?? null)
      setTargetTrackEvidence(tEvRes?.tracklets?.[0] ?? null)
    } catch (err: any) {
      setDetailError(err?.message || 'Failed to load candidate detail.')
    } finally {
      setEvidenceLoading(false)
      setLoadingDetail(false)
    }
  }, [matchId, jobId, selectedCandidateId, status?.reconciliation_run_id])

  useEffect(() => {
    loadSelectedCandidateDetail()
  }, [loadSelectedCandidateDetail])

  const handleLoadContactSheets = async (nextOffset: number) => {
    if (!matchId || !jobId) return
    try {
      setContactSheetsLoading(true)
      const res = await fetchEvidenceContactSheets(matchId, jobId, { offset: nextOffset, limit: 4 })
      setContactSheets(res.pages || [])
      setContactSheetsTotal(res.total ?? 0)
    } catch {
      setContactSheets([])
    } finally {
      setContactSheetsLoading(false)
    }
  }

  const handleRunReconciliation = async (req: ReconciliationRunRequest) => {
    if (!matchId || !jobId || running) return
    try {
      setRunning(true)
      setRunMessage(null)
      setListError(null)
      const res = await runJobReconciliation(matchId, jobId, req)
      const count = res.manifest?.candidate_count ?? 0
      const reused = res.idempotent_reuse ? ' (reused identical existing run)' : ''
      setRunMessage(
        `Shadow reconciliation ${res.manifest?.reconciliation_run_id} completed in ${req.reconciliation_mode} mode${reused}: ${count} candidate(s) recorded.`
      )
      setOffset(0)
      await loadWorkspaceData()
    } catch (err: any) {
      setListError(err?.message || 'Failed to execute shadow-mode reconciliation run.')
    } finally {
      setRunning(false)
    }
  }

  const handleSubmitReview = async (params: {
    trackId: number
    action: HumanReviewAction
    candidateId?: string
    playerId?: string
    notes?: string
    acknowledgeOverlap: boolean
  }): Promise<boolean> => {
    if (!matchId || !jobId || submittingReview) return false
    try {
      setSubmittingReview(true)
      setReviewError(null)
      setReviewSuccess(null)
      const res = await submitIdentityReview(matchId, {
        track_id: params.trackId,
        job_id: jobId,
        action: params.action,
        candidate_id: params.candidateId,
        assigned_player_id: params.playerId,
        notes: params.notes,
        reviewer: requireReviewerName(reviewerName),
        acknowledge_overlap: params.acknowledgeOverlap,
      })
      setReviewSuccess(
        res.message || `Persisted human review decision (${res.lifecycle_state || params.action}) for Track #${params.trackId}.`
      )
      await Promise.all([loadWorkspaceData(), loadSelectedCandidateDetail(), Promise.resolve(onReviewCommitted())])
      return true
    } catch (err: any) {
      setReviewError(err?.message || 'Failed to persist human review decision.')
      return false
    } finally {
      setSubmittingReview(false)
    }
  }

  const selectedCandObj = detail?.candidate || candidates.find((c) => c.candidate_id === selectedCandidateId) || null
  const isTrackAlreadyAssigned = Boolean(
    selectedCandObj &&
      (selectedCandObj.review_status === 'CONFIRMED' || selectedCandObj.review_status === 'MANUALLY_ASSIGNED')
  )

  const viewState = resolveReconciliationViewState({
    loading: loadingList,
    error: listError,
    hasJob: Boolean(jobId),
    memorySummary,
    status,
    candidateCount: candidates.length,
  })

  return (
    <div className="space-y-5">
      <ReconciliationOverviewPanel
        matchId={matchId}
        matchName={matchName}
        jobId={jobId}
        completedJobs={completedJobs}
        onSelectJob={onSelectJob}
        memorySummary={memorySummary}
        status={status}
        loadingStatus={loadingList}
        running={running}
        onRefresh={loadWorkspaceData}
        onRunReconciliation={handleRunReconciliation}
      />

      {runMessage && (
        <div className="bg-emerald-500/10 border border-emerald-500/30 text-emerald-300 text-xs px-4 py-2.5 rounded-lg">
          {runMessage}
        </div>
      )}

      <CandidateReviewTable
        viewState={viewState}
        error={listError}
        candidates={candidates}
        total={total}
        limit={limit}
        offset={offset}
        selectedCandidateId={selectedCandidateId}
        trackletFilter={trackletFilter}
        candidateTypeFilter={candidateTypeFilter}
        reviewStatusFilter={reviewStatusFilter}
        eligibleOnly={eligibleOnly}
        hasConflictFilter={hasConflictFilter}
        onTrackletFilterChange={(v) => {
          setOffset(0)
          setTrackletFilter(v)
        }}
        onCandidateTypeChange={(v) => {
          setOffset(0)
          setCandidateTypeFilter(v)
        }}
        onReviewStatusChange={(v) => {
          setOffset(0)
          setReviewStatusFilter(v)
        }}
        onEligibleOnlyChange={(v) => {
          setOffset(0)
          setEligibleOnly(v)
        }}
        onHasConflictChange={(v) => {
          setOffset(0)
          setHasConflictFilter(v)
        }}
        onClearFilters={() => {
          setOffset(0)
          setTrackletFilter('')
          setCandidateTypeFilter('all')
          setReviewStatusFilter('all')
          setEligibleOnly(false)
          setHasConflictFilter('all')
        }}
        onOffsetChange={setOffset}
        onSelectCandidate={(c) => {
          setSelectedCandidateId(c.candidate_id)
          setReviewError(null)
          setReviewSuccess(null)
        }}
        onRetry={loadWorkspaceData}
      />

      {viewState === 'ready' && (
        <CandidateComparisonPanel
          detail={detail}
          loadingDetail={loadingDetail}
          detailError={detailError}
          evidenceLoading={evidenceLoading}
          queryTrackEvidence={queryTrackEvidence}
          targetTrackEvidence={targetTrackEvidence}
          contextSnapshots={contextSnapshots}
          contextSnapshotsLoading={contextSnapshotsLoading}
          contactSheets={contactSheets}
          contactSheetsTotal={contactSheetsTotal}
          contactSheetsLoading={contactSheetsLoading}
          onLoadContactSheets={handleLoadContactSheets}
          isTrackAlreadyAssigned={isTrackAlreadyAssigned}
          activePlayers={activePlayers}
          teams={roster?.teams || []}
          reviewerName={reviewerName}
          submittingReview={submittingReview}
          reviewError={reviewError}
          reviewSuccess={reviewSuccess}
          onRetryDetail={loadSelectedCandidateDetail}
          onSubmitReview={handleSubmitReview}
        />
      )}
    </div>
  )
}

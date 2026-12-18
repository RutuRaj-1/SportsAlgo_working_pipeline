// frontend/src/components/identity/GroundTruthAnnotationSection.tsx
import { requireReviewerName } from '../../lib/reviewerName'
import React, { useCallback, useEffect, useMemo, useState } from 'react'
import {
  AlertTriangle,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  EyeOff,
  Film,
  History,
  Lock,
  Loader2,
  Maximize2,
  Plus,
  RefreshCw,
  Tag,
  UserPlus,
  X,
} from 'lucide-react'
import type {
  ContextSnapshotRecord,
  GroundTruthDatasetManifest,
  GroundTruthDatasetSplit,
  GroundTruthIdentity,
  GroundTruthLabelStatus,
  GroundTruthTrackletDetailResponse,
  GroundTruthTrackletQueueItem,
  ProcessingJob,
  RosterManifest,
} from '@/types'
import {
  annotateGroundTruthTracklet,
  createGroundTruthDataset,
  createGroundTruthIdentity,
  createGroundTruthRevision,
  fetchContextSnapshots,
  fetchGroundTruthDataset,
  fetchGroundTruthDatasets,
  fetchGroundTruthTrackletDetail,
  fetchGroundTruthTracklets,
  freezeGroundTruthDataset,
} from '@/services/api'
import { GT_CONDITION_TAGS, GT_LABEL_STATUS_OPTIONS } from '@/lib/evaluationState'
import { findClosestContextSnapshot } from '@/lib/reconciliationState'
import { StatusBadge } from '@/components/ui/StatusBadge'
import { ConfirmModal } from '@/components/ui/ConfirmModal'
import { formatIsoTimestamp } from '@/lib/utils'

interface GroundTruthAnnotationSectionProps {
  matchId: string
  matchName: string
  jobId: string | null
  completedJobs: ProcessingJob[]
  roster: RosterManifest | null
  annotatorId: string
  onSelectJob: (jobId: string) => void
  onDatasetChanged?: () => void
}

const PAGE_SIZE = 50

export const GroundTruthAnnotationSection: React.FC<GroundTruthAnnotationSectionProps> = ({
  matchId,
  matchName,
  jobId,
  completedJobs,
  roster,
  annotatorId,
  onSelectJob,
  onDatasetChanged,
}) => {
  const [datasets, setDatasets] = useState<GroundTruthDatasetManifest[]>([])
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>('')
  const [activeDataset, setActiveDataset] = useState<GroundTruthDatasetManifest | null>(null)
  const [identities, setIdentities] = useState<GroundTruthIdentity[]>([])

  const [newDatasetSplit, setNewDatasetSplit] = useState<GroundTruthDatasetSplit>('PILOT')
  const [doubleAnnotation, setDoubleAnnotation] = useState(false)
  const [datasetNotes, setDatasetNotes] = useState('')

  const [queueItems, setQueueItems] = useState<GroundTruthTrackletQueueItem[]>([])
  const [queueTotal, setQueueTotal] = useState(0)
  const [offset, setOffset] = useState(0)
  const [statusFilter, setStatusFilter] = useState('all')
  const [gtKeyFilter, setGtKeyFilter] = useState('all')
  const [trackletQuery, setTrackletQuery] = useState('')

  const [selectedTrackletId, setSelectedTrackletId] = useState<string | null>(null)
  const [detail, setDetail] = useState<GroundTruthTrackletDetailResponse | null>(null)
  const [contextSnapshots, setContextSnapshots] = useState<ContextSnapshotRecord[]>([])

  // Blind annotation form state
  const [labelStatus, setLabelStatus] = useState<GroundTruthLabelStatus>('IDENTIFIED')
  const [selectedGtKey, setSelectedGtKey] = useState<string>('')
  const [confidence, setConfidence] = useState<'HIGH' | 'MEDIUM' | 'LOW'>('HIGH')
  const [annotationNote, setAnnotationNote] = useState('')
  const [conditionTags, setConditionTags] = useState<string[]>([])
  const [changeReason, setChangeReason] = useState('')
  const [adjudicateMode, setAdjudicateMode] = useState(false)

  // New GT player creation form state
  const [newGtLabel, setNewGtLabel] = useState('')
  const [newGtRosterId, setNewGtRosterId] = useState('')
  const [newGtJersey, setNewGtJersey] = useState('')
  const [newGtTeamId, setNewGtTeamId] = useState('')

  // Modals / lightbox
  const [zoomImage, setZoomImage] = useState<{ url: string; caption: string } | null>(null)
  const [freezeConfirmOpen, setFreezeConfirmOpen] = useState(false)

  const [loading, setLoading] = useState(false)
  const [detailLoading, setDetailLoading] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  const activePlayers = useMemo(
    () => (roster?.players || []).filter((p) => p.status !== 'archived'),
    [roster]
  )

  const loadDatasets = useCallback(async () => {
    if (!matchId) return
    setLoading(true)
    setError(null)
    try {
      const resp = await fetchGroundTruthDatasets(matchId, jobId || undefined)
      setDatasets(resp.datasets || [])
      if (resp.datasets.length > 0) {
        const hasCurrent = resp.datasets.some((d) => d.dataset_id === selectedDatasetId)
        if (!hasCurrent) {
          setSelectedDatasetId(resp.datasets[0].dataset_id)
        }
      } else {
        setSelectedDatasetId('')
        setActiveDataset(null)
        setIdentities([])
        setQueueItems([])
        setQueueTotal(0)
        setDetail(null)
      }
    } catch (err: any) {
      setError(err?.message || 'Failed to load ground-truth datasets.')
    } finally {
      setLoading(false)
    }
  }, [matchId, jobId, selectedDatasetId])

  useEffect(() => {
    loadDatasets()
  }, [loadDatasets])

  const loadDatasetBundle = useCallback(
    async (dsId: string, nextOffset = offset) => {
      if (!matchId || !dsId) return
      setLoading(true)
      setError(null)
      try {
        const [dsDetail, queueResp] = await Promise.all([
          fetchGroundTruthDataset(matchId, dsId),
          fetchGroundTruthTracklets(matchId, dsId, {
            annotation_status: statusFilter,
            gt_identity_key: gtKeyFilter,
            tracklet_id: trackletQuery.trim() || undefined,
            limit: PAGE_SIZE,
            offset: nextOffset,
          }),
        ])
        setActiveDataset(dsDetail)
        setIdentities(dsDetail.identities || [])
        setQueueItems(queueResp.tracklets || [])
        setQueueTotal(queueResp.total || 0)
        if (queueResp.tracklets.length > 0) {
          const stillVisible = queueResp.tracklets.some((t) => t.tracklet_id === selectedTrackletId)
          if (!stillVisible) {
            setSelectedTrackletId(queueResp.tracklets[0].tracklet_id)
          }
        } else {
          setSelectedTrackletId(null)
          setDetail(null)
        }
      } catch (err: any) {
        setError(err?.message || 'Failed to load ground-truth queue.')
      } finally {
        setLoading(false)
      }
    },
    [matchId, offset, statusFilter, gtKeyFilter, trackletQuery, selectedTrackletId]
  )

  useEffect(() => {
    if (selectedDatasetId) {
      loadDatasetBundle(selectedDatasetId, offset)
    }
  }, [selectedDatasetId, offset, statusFilter, gtKeyFilter, trackletQuery, loadDatasetBundle])

  const loadTrackletDetail = useCallback(async () => {
    if (!matchId || !selectedDatasetId || !selectedTrackletId) {
      setDetail(null)
      return
    }
    setDetailLoading(true)
    try {
      const resp = await fetchGroundTruthTrackletDetail(matchId, selectedDatasetId, selectedTrackletId)
      setDetail(resp)
      setIdentities(resp.identities || [])
      const ann = resp.annotation
      if (ann) {
        setLabelStatus((ann.label_status as GroundTruthLabelStatus) || 'IDENTIFIED')
        setSelectedGtKey(ann.gt_identity_key || resp.identities?.[0]?.gt_identity_key || '')
        setConfidence((ann.annotation_confidence as 'HIGH' | 'MEDIUM' | 'LOW') || 'HIGH')
        setAnnotationNote(ann.annotation_note || '')
        setConditionTags(ann.condition_tags || [])
        setAdjudicateMode(ann.adjudication_status === 'DISAGREEMENT')
      } else {
        setLabelStatus('IDENTIFIED')
        setSelectedGtKey(resp.identities?.[0]?.gt_identity_key || '')
        setConfidence('HIGH')
        setAnnotationNote('')
        setConditionTags([])
        setAdjudicateMode(false)
      }
      setChangeReason('')
    } catch (err: any) {
      setError(err?.message || 'Failed to inspect tracklet evidence.')
    } finally {
      setDetailLoading(false)
    }
  }, [matchId, selectedDatasetId, selectedTrackletId])

  useEffect(() => {
    loadTrackletDetail()
  }, [loadTrackletDetail])

  useEffect(() => {
    if (!matchId || !jobId) return
    fetchContextSnapshots(matchId, jobId)
      .then((res) => setContextSnapshots(res.snapshots || []))
      .catch(() => setContextSnapshots([]))
  }, [matchId, jobId])

  const handleCreateDataset = async () => {
    if (!jobId) {
      setError('Select a completed CV job first before creating a ground-truth dataset.')
      return
    }
    setSubmitting(true)
    setError(null)
    setNotice(null)
    try {
      const created = await createGroundTruthDataset(matchId, jobId, {
        annotator_id: requireReviewerName(annotatorId, 'Annotator'),
        dataset_split: newDatasetSplit,
        double_annotation_enabled: doubleAnnotation,
        notes: datasetNotes,
      })
      setNotice(`Created blind DRAFT ground-truth dataset ${created.dataset_id} (${created.dataset_split}).`)
      setDatasetNotes('')
      setSelectedDatasetId(created.dataset_id)
      await loadDatasets()
      onDatasetChanged?.()
    } catch (err: any) {
      setError(err?.message || 'Failed to create ground-truth dataset.')
    } finally {
      setSubmitting(false)
    }
  }

  const handleCreateIdentity = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!selectedDatasetId) return
    setSubmitting(true)
    setError(null)
    setNotice(null)
    try {
      const created = await createGroundTruthIdentity(matchId, selectedDatasetId, {
        annotator_id: requireReviewerName(annotatorId, 'Annotator'),
        display_label: newGtLabel.trim() || undefined,
        roster_player_id: newGtRosterId || undefined,
        jersey_number: newGtJersey.trim() || undefined,
        team_id: newGtTeamId || undefined,
      })
      setNotice(`Created ground-truth player ${created.gt_identity_key}.`)
      setNewGtLabel('')
      setNewGtJersey('')
      setNewGtRosterId('')
      setSelectedGtKey(created.gt_identity_key)
      await loadDatasetBundle(selectedDatasetId, offset)
      await loadTrackletDetail()
    } catch (err: any) {
      setError(err?.message || 'Failed to create ground-truth identity.')
    } finally {
      setSubmitting(false)
    }
  }

  const handleSaveAnnotation = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!selectedDatasetId || !selectedTrackletId) return
    setSubmitting(true)
    setError(null)
    setNotice(null)
    try {
      const res = await annotateGroundTruthTracklet(matchId, selectedDatasetId, selectedTrackletId, {
        annotator_id: requireReviewerName(annotatorId, 'Annotator'),
        label_status: labelStatus,
        gt_identity_key: labelStatus === 'IDENTIFIED' ? selectedGtKey || undefined : undefined,
        annotation_confidence: confidence,
        annotation_note: annotationNote,
        condition_tags: conditionTags,
        change_reason: changeReason,
        adjudicate: adjudicateMode,
      })
      setNotice(
        `Saved blind ground-truth label '${res.annotation.label_status}' for ${selectedTrackletId} ` +
          `(${res.annotation.adjudication_status}).`
      )
      await loadDatasetBundle(selectedDatasetId, offset)
      await loadTrackletDetail()
      onDatasetChanged?.()
    } catch (err: any) {
      setError(err?.message || 'Failed to save ground-truth annotation.')
    } finally {
      setSubmitting(false)
    }
  }

  const handleFreezeDataset = async () => {
    if (!selectedDatasetId) return
    setFreezeConfirmOpen(false)
    setSubmitting(true)
    setError(null)
    setNotice(null)
    try {
      const frozen = await freezeGroundTruthDataset(matchId, selectedDatasetId, {
        annotator_id: requireReviewerName(annotatorId, 'Annotator'),
        freeze_note: 'Frozen for Re-ID evaluation after blind tracklet inspection.',
      })
      setNotice(`Froze dataset ${frozen.dataset_id} revision ${frozen.dataset_revision}. It is now immutable.`)
      await loadDatasets()
      await loadDatasetBundle(selectedDatasetId, offset)
      onDatasetChanged?.()
    } catch (err: any) {
      setError(err?.message || 'Cannot freeze ground-truth dataset.')
    } finally {
      setSubmitting(false)
    }
  }

  const handleCreateRevision = async () => {
    if (!selectedDatasetId) return
    setSubmitting(true)
    setError(null)
    setNotice(null)
    try {
      const nextRev = await createGroundTruthRevision(matchId, selectedDatasetId, {
        annotator_id: requireReviewerName(annotatorId, 'Annotator'),
        reason: 'Created editable DRAFT revision from frozen snapshot.',
      })
      setNotice(`Created new DRAFT revision ${nextRev.dataset_revision} (${nextRev.dataset_id}).`)
      setSelectedDatasetId(nextRev.dataset_id)
      await loadDatasets()
      onDatasetChanged?.()
    } catch (err: any) {
      setError(err?.message || 'Failed to create new revision.')
    } finally {
      setSubmitting(false)
    }
  }

  const toggleConditionTag = (tag: string) => {
    setConditionTags((prev) => (prev.includes(tag) ? prev.filter((t) => t !== tag) : [...prev, tag]))
  }

  const closestSnapshot = useMemo(() => {
    const t0 = detail?.tracklet?.first_seen_timestamp
    if (typeof t0 !== 'number' || contextSnapshots.length === 0) return null
    return findClosestContextSnapshot(contextSnapshots, t0)
  }, [detail, contextSnapshots])

  const isFrozen = activeDataset?.dataset_status === 'FROZEN'
  const comp = activeDataset?.annotation_completeness
  const totalPages = Math.max(1, Math.ceil(queueTotal / PAGE_SIZE))
  const currentPage = Math.floor(offset / PAGE_SIZE) + 1

  return (
    <div className="space-y-5">
      {/* Blind Mode Guarantee Banner */}
      <div className="bg-slate-900 border border-emerald-500/30 rounded-xl p-4 flex flex-col md:flex-row md:items-center md:justify-between gap-3">
        <div className="flex items-start gap-3">
          <EyeOff className="w-5 h-5 text-emerald-400 shrink-0 mt-0.5" />
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-sm font-semibold text-white">Independent Blind Ground-Truth Annotation</span>
              <span className="px-2 py-0.5 rounded bg-emerald-500/15 border border-emerald-500/30 text-[11px] font-medium text-emerald-300">
                BLIND_MODE · PREDICTIONS WITHHELD
              </span>
            </div>
            <p className="text-xs text-slate-400 mt-1">
              Reconciliation rankings, cosine similarities, and model player proposals are hidden here so ground-truth labels remain scientifically independent for {matchName}.
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2 text-xs text-slate-300">
          <span>Active Job:</span>
          <select
            aria-label="Select CV Job for Ground Truth"
            value={jobId || ''}
            onChange={(e) => onSelectJob(e.target.value)}
            className="px-2.5 py-1.5 bg-slate-950 border border-slate-700 rounded-lg text-xs text-white"
          >
            {completedJobs.length === 0 && <option value="">No completed CV job</option>}
            {completedJobs.map((j) => (
              <option key={j.job_id} value={j.job_id}>
                {j.job_id} ({j.pipeline_id})
              </option>
            ))}
          </select>
        </div>
      </div>

      {error && (
        <div className="bg-rose-500/10 border border-rose-500/30 text-rose-200 text-xs px-4 py-3 rounded-lg flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0 text-rose-400" />
          <span>{error}</span>
        </div>
      )}
      {notice && (
        <div className="bg-emerald-500/10 border border-emerald-500/30 text-emerald-200 text-xs px-4 py-3 rounded-lg flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 shrink-0 text-emerald-400" />
          <span>{notice}</span>
        </div>
      )}

      {/* Dataset Selector & Creation Controls */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <div className="xl:col-span-7 bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-white">Ground-Truth Dataset & Revision</h2>
              <p className="text-xs text-slate-400">
                Select a dataset revision or freeze completed annotations prior to Re-ID evaluation.
              </p>
            </div>
            <button
              type="button"
              onClick={loadDatasets}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs text-slate-200"
            >
              <RefreshCw className="w-3.5 h-3.5" /> Refresh
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <select
              aria-label="Select Ground Truth Dataset"
              value={selectedDatasetId}
              onChange={(e) => {
                setSelectedDatasetId(e.target.value)
                setOffset(0)
              }}
              className="flex-1 min-w-[240px] px-3 py-2 bg-slate-950 border border-slate-700 rounded-lg text-xs text-white"
            >
              {datasets.length === 0 && <option value="">No ground-truth datasets yet</option>}
              {datasets.map((d) => (
                <option key={d.dataset_id} value={d.dataset_id}>
                  {d.dataset_id} · rev {d.dataset_revision} · {d.dataset_status} · {d.dataset_split} ({d.annotation_completeness?.identified_count || 0} IDs)
                </option>
              ))}
            </select>

            {activeDataset && (
              <>
                <StatusBadge status={activeDataset.dataset_status} />
                {activeDataset.dataset_status === 'DRAFT' ? (
                  <button
                    type="button"
                    disabled={submitting || !comp || comp.annotated_count === 0}
                    onClick={() => setFreezeConfirmOpen(true)}
                    className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-amber-500 hover:bg-amber-400 text-slate-950 font-semibold text-xs disabled:opacity-40"
                  >
                    <Lock className="w-3.5 h-3.5" /> Freeze Dataset
                  </button>
                ) : (
                  <button
                    type="button"
                    disabled={submitting}
                    onClick={handleCreateRevision}
                    className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-600 text-xs text-white font-medium disabled:opacity-40"
                  >
                    <Plus className="w-3.5 h-3.5" /> New Editable Revision
                  </button>
                )}
              </>
            )}
          </div>

          {activeDataset && comp && (
            <div className="grid grid-cols-2 sm:grid-cols-6 gap-2 pt-2 border-t border-slate-800 text-center">
              <div className="bg-slate-950 border border-slate-800 rounded-lg p-2">
                <div className="text-[11px] text-slate-400">Source Tracklets</div>
                <div className="text-sm font-bold text-white">{comp.total_source_tracklets}</div>
              </div>
              <div className="bg-slate-950 border border-slate-800 rounded-lg p-2">
                <div className="text-[11px] text-slate-400">Annotated</div>
                <div className="text-sm font-bold text-emerald-400">
                  {comp.annotated_count} ({comp.completeness_pct}%)
                </div>
              </div>
              <div className="bg-slate-950 border border-slate-800 rounded-lg p-2">
                <div className="text-[11px] text-slate-400">Identified</div>
                <div className="text-sm font-bold text-white">{comp.identified_count}</div>
              </div>
              <div className="bg-slate-950 border border-slate-800 rounded-lg p-2">
                <div className="text-[11px] text-slate-400">GT Players</div>
                <div className="text-sm font-bold text-sky-400">{comp.distinct_gt_identities}</div>
              </div>
              <div className="bg-slate-950 border border-slate-800 rounded-lg p-2">
                <div className="text-[11px] text-slate-400">Unresolved</div>
                <div className="text-sm font-bold text-amber-300">
                  {comp.unknown_count + comp.ambiguous_count + comp.insufficient_visual_evidence_count}
                </div>
              </div>
              <div className="bg-slate-950 border border-slate-800 rounded-lg p-2">
                <div className="text-[11px] text-slate-400">Disagreements</div>
                <div className={`text-sm font-bold ${comp.disagreement_count > 0 ? 'text-rose-400' : 'text-slate-300'}`}>
                  {comp.disagreement_count}
                </div>
              </div>
            </div>
          )}
        </div>

        {/* New Dataset Form */}
        <div className="xl:col-span-5 bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3">
          <h2 className="text-sm font-semibold text-white">Create Blind Annotation Dataset</h2>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs">
            <label className="space-y-1">
              <span className="text-slate-400">Split Tag</span>
              <select
                value={newDatasetSplit}
                onChange={(e) => setNewDatasetSplit(e.target.value as GroundTruthDatasetSplit)}
                className="w-full px-2.5 py-2 bg-slate-950 border border-slate-700 rounded-lg text-white"
              >
                <option value="PILOT">PILOT (Single-Match Pilot)</option>
                <option value="DEVELOPMENT">DEVELOPMENT</option>
                <option value="HOLDOUT">HOLDOUT</option>
              </select>
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">Dataset Notes</span>
              <input
                type="text"
                value={datasetNotes}
                onChange={(e) => setDatasetNotes(e.target.value)}
                placeholder="e.g. Night trial independent pass"
                className="w-full px-2.5 py-2 bg-slate-950 border border-slate-700 rounded-lg text-white"
              />
            </label>
          </div>
          <div className="flex flex-wrap items-center justify-between gap-3">
            <label className="inline-flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={doubleAnnotation}
                onChange={(e) => setDoubleAnnotation(e.target.checked)}
                className="rounded border-slate-700 bg-slate-950"
              />
              Enable dual-annotator disagreement tracking
            </label>
            <button
              type="button"
              disabled={submitting || !jobId}
              onClick={handleCreateDataset}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold text-xs disabled:opacity-40"
            >
              {submitting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Plus className="w-3.5 h-3.5" />}
              New Blind Dataset
            </button>
          </div>
        </div>
      </div>

      {/* Main Split Queue + Evidence & Annotation Workbench */}
      {selectedDatasetId && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          {/* Left Column: Blind Source Tracklet Queue */}
          <div className="lg:col-span-5 bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-white">Source Tracklet Queue ({queueTotal})</h3>
              {loading && <Loader2 className="w-4 h-4 animate-spin text-emerald-400" />}
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 text-xs">
              <select
                aria-label="Filter GT Annotation Status"
                value={statusFilter}
                onChange={(e) => {
                  setStatusFilter(e.target.value)
                  setOffset(0)
                }}
                className="px-2.5 py-1.5 bg-slate-950 border border-slate-700 rounded-lg text-white"
              >
                {GT_LABEL_STATUS_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>

              <select
                aria-label="Filter by GT Player Key"
                value={gtKeyFilter}
                onChange={(e) => {
                  setGtKeyFilter(e.target.value)
                  setOffset(0)
                }}
                className="px-2.5 py-1.5 bg-slate-950 border border-slate-700 rounded-lg text-white"
              >
                <option value="all">All GT Players</option>
                {identities.map((id) => (
                  <option key={id.gt_identity_key} value={id.gt_identity_key}>
                    {id.gt_identity_key} ({id.roster_display_label || 'Player'})
                  </option>
                ))}
              </select>

              <input
                type="text"
                value={trackletQuery}
                onChange={(e) => {
                  setTrackletQuery(e.target.value)
                  setOffset(0)
                }}
                placeholder="Search tracklet ID..."
                className="px-2.5 py-1.5 bg-slate-950 border border-slate-700 rounded-lg text-white"
              />
            </div>

            <div className="space-y-1.5 max-h-[600px] overflow-y-auto pr-1">
              {queueItems.length === 0 ? (
                <div className="text-xs text-slate-400 bg-slate-950 border border-slate-800 rounded-lg p-4 text-center">
                  No source tracklets match the selected ground-truth filters.
                </div>
              ) : (
                queueItems.map((item) => {
                  const selected = item.tracklet_id === selectedTrackletId
                  return (
                    <button
                      key={item.tracklet_id}
                      type="button"
                      onClick={() => setSelectedTrackletId(item.tracklet_id)}
                      className={`w-full text-left p-2.5 rounded-lg border transition-colors flex items-center gap-3 ${
                        selected
                          ? 'bg-emerald-500/10 border-emerald-500/50'
                          : 'bg-slate-950 border-slate-800 hover:border-slate-700'
                      }`}
                    >
                      {item.preview_crop_url ? (
                        <img
                          src={item.preview_crop_url}
                          loading="lazy"
                          alt={item.tracklet_id}
                          className="w-10 h-14 object-cover rounded bg-slate-900 border border-slate-800 shrink-0"
                        />
                      ) : (
                        <div className="w-10 h-14 rounded bg-slate-900 border border-slate-800 flex items-center justify-center text-[10px] text-slate-500 shrink-0">
                          No crop
                        </div>
                      )}
                      <div className="min-w-0 flex-1 space-y-1">
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-xs font-semibold text-white truncate">
                            Track #{item.source_track_id} ({item.tracklet_id})
                          </span>
                          <StatusBadge status={item.annotation_status} />
                        </div>
                        <div className="text-[11px] text-slate-400">
                          f{item.first_frame}–f{item.last_frame} · {item.first_seen_timestamp.toFixed(1)}s–{item.last_seen_timestamp.toFixed(1)}s ({item.duration_seconds.toFixed(1)}s)
                        </div>
                        <div className="flex flex-wrap items-center gap-2 text-[11px]">
                          <span className="text-slate-400">
                            Samples: <strong className="text-slate-200">{item.eligible_sample_count}/{item.evidence_sample_count}</strong>
                          </span>
                          {item.gt_identity_key && (
                            <span className="px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-300 font-medium">
                              {item.gt_identity_key}
                            </span>
                          )}
                          {item.adjudication_status === 'DISAGREEMENT' && (
                            <span className="px-1.5 py-0.5 rounded bg-rose-500/20 text-rose-300 font-medium">
                              DISAGREEMENT
                            </span>
                          )}
                        </div>
                      </div>
                    </button>
                  )
                })
              )}
            </div>

            {queueTotal > PAGE_SIZE && (
              <div className="flex items-center justify-between pt-2 border-t border-slate-800 text-xs text-slate-300">
                <span>
                  Page {currentPage} / {totalPages} ({queueTotal} tracklets)
                </span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={offset === 0}
                    onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
                    className="p-1.5 rounded border border-slate-700 disabled:opacity-40"
                  >
                    <ChevronLeft className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    disabled={offset + PAGE_SIZE >= queueTotal}
                    onClick={() => setOffset(offset + PAGE_SIZE)}
                    className="p-1.5 rounded border border-slate-700 disabled:opacity-40"
                  >
                    <ChevronRight className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            )}
          </div>

          {/* Right Column: Evidence Inspector, Static Ref Lookup, and GT Labeling Form */}
          <div className="lg:col-span-7 space-y-4">
            {detailLoading ? (
              <div className="bg-slate-900 border border-slate-800 rounded-xl p-10 flex items-center justify-center text-slate-400 text-xs gap-2">
                <Loader2 className="w-4 h-4 animate-spin text-emerald-400" />
                Loading blind tracklet evidence...
              </div>
            ) : !detail ? (
              <div className="bg-slate-900 border border-slate-800 rounded-xl p-10 text-center text-xs text-slate-400">
                Select a tracklet from the queue to inspect crops and record an independent ground-truth identity.
              </div>
            ) : (
              <>
                {/* Evidence Crops + Metadata */}
                <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h3 className="text-sm font-semibold text-white">
                        Track #{detail.tracklet.source_track_id} Evidence Samples
                      </h3>
                      <p className="text-xs text-slate-400">
                        Span: {detail.tracklet.first_seen_timestamp}s – {detail.tracklet.last_seen_timestamp}s ({detail.tracklet.timestamp_source}) · Status: {detail.tracklet.evidence_status} · Vis: {detail.tracklet.visibility_mask_status}
                      </p>
                    </div>
                    {isFrozen && (
                      <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-amber-500/15 border border-amber-500/30 text-xs text-amber-200">
                        <Lock className="w-3.5 h-3.5" /> Frozen Revision (Read-Only)
                      </span>
                    )}
                  </div>

                  {detail.tracklet.crops && detail.tracklet.crops.length > 0 ? (
                    <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-5 gap-2.5">
                      {detail.tracklet.crops.map((c: any) => (
                        <div
                          key={c.sample_id || `${c.frame_id}_${c.src_det_idx}`}
                          className="bg-slate-950 border border-slate-800 rounded-lg overflow-hidden text-[10px]"
                        >
                          {c.url ? (
                            <button
                              type="button"
                              onClick={() =>
                                setZoomImage({
                                  url: c.url,
                                  caption: `Track #${detail.tracklet.source_track_id} · Frame ${c.frame_id} · ${
                                    typeof c.timestamp_seconds === 'number' ? `${c.timestamp_seconds.toFixed(2)}s` : ''
                                  }`,
                                })
                              }
                              className="relative group block w-full"
                            >
                              <img
                                src={c.url}
                                loading="lazy"
                                alt={`Frame ${c.frame_id}`}
                                className="w-full h-28 object-cover"
                              />
                              <span className="absolute top-1 right-1 p-1 rounded bg-slate-950/70 text-white opacity-0 group-hover:opacity-100">
                                <Maximize2 className="w-3 h-3" />
                              </span>
                            </button>
                          ) : (
                            <div className="h-28 flex items-center justify-center text-slate-500">Unavailable</div>
                          )}
                          <div className="p-1.5 space-y-0.5 text-slate-400">
                            <div className="text-slate-200 font-medium">
                              f{c.frame_id} · {typeof c.timestamp_seconds === 'number' ? `${c.timestamp_seconds.toFixed(2)}s` : '—'}
                            </div>
                            <div>
                              Q={typeof c.crop_quality_score === 'number' ? c.crop_quality_score.toFixed(2) : '—'} ·{' '}
                              {c.sample_eligible ? 'Eligible' : 'Gated'}
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="bg-slate-950 border border-slate-800 rounded-lg p-4 text-xs text-slate-400">
                      Prompt 03 tracklet crop evidence has not been generated yet for this job. You may inspect scene timestamps below or run Tracklet Evidence Extraction before finalizing annotations.
                    </div>
                  )}

                  {/* Scene Navigation Snapshot + Static Reference Gallery */}
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3 pt-2 border-t border-slate-800">
                    <div className="bg-slate-950 border border-slate-800 rounded-lg p-2.5 space-y-1.5">
                      <div className="flex items-center justify-between text-[11px] font-semibold text-slate-200">
                        <span className="flex items-center gap-1.5">
                          <Film className="w-3.5 h-3.5 text-sky-400" /> Scene Navigation Only
                        </span>
                        <span className="text-[10px] text-amber-300">NOT Identity Evidence</span>
                      </div>
                      {closestSnapshot && closestSnapshot.url ? (
                        <button
                          type="button"
                          onClick={() =>
                            setZoomImage({
                              url: closestSnapshot.url || '',
                              caption: `Scene Navigation Snapshot · Frame ${closestSnapshot.frame_id} · ${closestSnapshot.timestamp_seconds.toFixed(2)}s`,
                            })
                          }
                          className="w-full text-left space-y-1"
                        >
                          <img
                            src={closestSnapshot.url}
                            loading="lazy"
                            alt={`Snapshot f${closestSnapshot.frame_id}`}
                            className="w-full h-24 object-cover rounded border border-slate-800"
                          />
                          <div className="text-[10px] text-slate-400">
                            Nearest frame f{closestSnapshot.frame_id} ({closestSnapshot.timestamp_seconds.toFixed(2)}s)
                          </div>
                        </button>
                      ) : (
                        <div className="text-[11px] text-slate-500">No context snapshots available.</div>
                      )}
                    </div>

                    <div className="bg-slate-950 border border-slate-800 rounded-lg p-2.5 space-y-1.5">
                      <div className="text-[11px] font-semibold text-slate-200">
                        Static Reference Assets (Unverified by Model)
                      </div>
                      {detail.static_reference_assets.length > 0 ? (
                        <div className="flex gap-2 overflow-x-auto pb-1">
                          {detail.static_reference_assets.slice(0, 6).map((ref) => (
                            <button
                              key={ref.asset_id}
                              type="button"
                              onClick={() =>
                                setZoomImage({
                                  url: ref.url,
                                  caption: `Static Reference · ${ref.category || 'Reference'} (${ref.team_side || 'Match'})`,
                                })
                              }
                              className="shrink-0 w-16 space-y-1 text-left"
                            >
                              <img
                                src={ref.url}
                                loading="lazy"
                                alt={ref.filename || ref.asset_id}
                                className="w-16 h-16 object-cover rounded border border-slate-800"
                              />
                              <div className="text-[9px] text-slate-400 truncate">{ref.category || 'Ref'}</div>
                            </button>
                          ))}
                        </div>
                      ) : (
                        <div className="text-[11px] text-slate-500">No static reference assets uploaded.</div>
                      )}
                    </div>
                  </div>
                </div>

                {/* Create GT Identity + Annotate Form */}
                <div className="grid grid-cols-1 md:grid-cols-12 gap-4">
                  {/* Create New GT Physical Player */}
                  <form
                    onSubmit={handleCreateIdentity}
                    className="md:col-span-5 bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-2.5 text-xs"
                  >
                    <div className="flex items-center gap-1.5 font-semibold text-white text-sm">
                      <UserPlus className="w-4 h-4 text-emerald-400" />
                      New GT Player Identity
                    </div>
                    <p className="text-[11px] text-slate-400">
                      Creates match-scoped <code>GT_PLAYER_xxx</code> independent of AI proposals.
                    </p>
                    <input
                      type="text"
                      disabled={isFrozen}
                      value={newGtLabel}
                      onChange={(e) => setNewGtLabel(e.target.value)}
                      placeholder="Display label (e.g. Yellow Striker #9)"
                      className="w-full px-2.5 py-1.5 bg-slate-950 border border-slate-700 rounded-lg text-white disabled:opacity-50"
                    />
                    <div className="grid grid-cols-2 gap-2">
                      <input
                        type="text"
                        disabled={isFrozen}
                        value={newGtJersey}
                        onChange={(e) => setNewGtJersey(e.target.value)}
                        placeholder="Jersey # (opt)"
                        className="px-2.5 py-1.5 bg-slate-950 border border-slate-700 rounded-lg text-white disabled:opacity-50"
                      />
                      <select
                        disabled={isFrozen}
                        value={newGtTeamId}
                        onChange={(e) => setNewGtTeamId(e.target.value)}
                        className="px-2 py-1.5 bg-slate-950 border border-slate-700 rounded-lg text-white disabled:opacity-50"
                      >
                        <option value="">Team (opt)</option>
                        {(roster?.teams || []).map((t) => (
                          <option key={t.team_id} value={t.team_id}>
                            {t.team_name}
                          </option>
                        ))}
                      </select>
                    </div>
                    <select
                      disabled={isFrozen}
                      value={newGtRosterId}
                      onChange={(e) => setNewGtRosterId(e.target.value)}
                      className="w-full px-2.5 py-1.5 bg-slate-950 border border-slate-700 rounded-lg text-white disabled:opacity-50"
                    >
                      <option value="">Optional Roster Linkage (None)</option>
                      {activePlayers.map((p) => (
                        <option key={p.player_id} value={p.player_id}>
                          {p.player_name} {p.jersey_number ? `(#${p.jersey_number})` : ''}
                        </option>
                      ))}
                    </select>
                    <button
                      type="submit"
                      disabled={submitting || isFrozen}
                      className="w-full py-2 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-600 text-white font-semibold disabled:opacity-40"
                    >
                      Create GT Identity
                    </button>
                  </form>

                  {/* Tracklet Annotation Submission */}
                  <form
                    onSubmit={handleSaveAnnotation}
                    className="md:col-span-7 bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3 text-xs"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-white text-sm">Assign Independent Label</span>
                      <span className="text-[11px] text-slate-400">Annotator: {annotatorId}</span>
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                      <label className="space-y-1">
                        <span className="text-slate-400">Label Status</span>
                        <select
                          disabled={isFrozen}
                          value={labelStatus}
                          onChange={(e) => setLabelStatus(e.target.value as GroundTruthLabelStatus)}
                          className="w-full px-2.5 py-1.5 bg-slate-950 border border-slate-700 rounded-lg text-white disabled:opacity-50"
                        >
                          <option value="IDENTIFIED">IDENTIFIED</option>
                          <option value="UNKNOWN">UNKNOWN</option>
                          <option value="AMBIGUOUS">AMBIGUOUS</option>
                          <option value="INSUFFICIENT_VISUAL_EVIDENCE">INSUFFICIENT_VISUAL_EVIDENCE</option>
                          <option value="CONTAMINATED_TRACKLET">CONTAMINATED_TRACKLET</option>
                          <option value="NOT_EVALUABLE">NOT_EVALUABLE</option>
                        </select>
                      </label>

                      <label className="space-y-1">
                        <span className="text-slate-400">Confidence</span>
                        <select
                          disabled={isFrozen}
                          value={confidence}
                          onChange={(e) => setConfidence(e.target.value as 'HIGH' | 'MEDIUM' | 'LOW')}
                          className="w-full px-2.5 py-1.5 bg-slate-950 border border-slate-700 rounded-lg text-white disabled:opacity-50"
                        >
                          <option value="HIGH">HIGH</option>
                          <option value="MEDIUM">MEDIUM</option>
                          <option value="LOW">LOW</option>
                        </select>
                      </label>
                    </div>

                    {labelStatus === 'IDENTIFIED' && (
                      <label className="block space-y-1">
                        <span className="text-slate-400">Ground-Truth Player Identity</span>
                        <select
                          disabled={isFrozen}
                          value={selectedGtKey}
                          onChange={(e) => setSelectedGtKey(e.target.value)}
                          className="w-full px-2.5 py-1.5 bg-slate-950 border border-slate-700 rounded-lg text-white disabled:opacity-50"
                        >
                          <option value="">Select GT_PLAYER_xxx...</option>
                          {identities.map((id) => (
                            <option key={id.gt_identity_key} value={id.gt_identity_key}>
                              {id.gt_identity_key} — {id.roster_display_label || 'Player'}{' '}
                              {id.jersey_number ? `(#${id.jersey_number})` : ''}
                            </option>
                          ))}
                        </select>
                      </label>
                    )}

                    <div className="space-y-1.5">
                      <span className="text-slate-400 flex items-center gap-1">
                        <Tag className="w-3 h-3" /> Optional Evidence / Environment Tags
                      </span>
                      <div className="flex flex-wrap gap-1.5">
                        {GT_CONDITION_TAGS.map((tg) => {
                          const active = conditionTags.includes(tg.value)
                          return (
                            <button
                              key={tg.value}
                              type="button"
                              disabled={isFrozen}
                              onClick={() => toggleConditionTag(tg.value)}
                              className={`px-2 py-0.5 rounded border text-[10px] font-medium transition-colors ${
                                active
                                  ? 'bg-emerald-500/20 border-emerald-500 text-emerald-200'
                                  : 'bg-slate-950 border-slate-800 text-slate-400 hover:text-slate-200'
                              }`}
                            >
                              {tg.label}
                            </button>
                          )
                        })}
                      </div>
                    </div>

                    <textarea
                      rows={2}
                      disabled={isFrozen}
                      value={annotationNote}
                      onChange={(e) => setAnnotationNote(e.target.value)}
                      placeholder="Evidence-backed note (e.g. jersey visible from angle, heavy occlusion, mixed ID)..."
                      className="w-full px-2.5 py-1.5 bg-slate-950 border border-slate-700 rounded-lg text-white disabled:opacity-50"
                    />

                    {detail.annotation?.adjudication_status === 'DISAGREEMENT' && (
                      <label className="flex items-center gap-2 text-amber-200 bg-amber-500/10 border border-amber-500/30 rounded-lg p-2">
                        <input
                          type="checkbox"
                          checked={adjudicateMode}
                          onChange={(e) => setAdjudicateMode(e.target.checked)}
                        />
                        <span>Submit as Adjudicator Decision (resolves double-annotation disagreement)</span>
                      </label>
                    )}

                    <button
                      type="submit"
                      disabled={
                        submitting ||
                        isFrozen ||
                        (labelStatus === 'IDENTIFIED' && !selectedGtKey)
                      }
                      className="w-full py-2 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold disabled:opacity-40"
                    >
                      {submitting ? 'Saving Ground-Truth Label...' : 'Save Ground-Truth Label'}
                    </button>
                  </form>
                </div>

                {/* Annotation History Audit Trail */}
                {detail.annotation_history.length > 0 && (
                  <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-2">
                    <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
                      <History className="w-3.5 h-3.5 text-slate-400" />
                      Tracklet Annotation Audit History ({detail.annotation_history.length})
                    </div>
                    <div className="space-y-1.5 max-h-40 overflow-y-auto text-[11px]">
                      {detail.annotation_history.map((ev) => (
                        <div
                          key={ev.event_id}
                          className="bg-slate-950 border border-slate-800 rounded px-2.5 py-1.5 flex items-center justify-between gap-2"
                        >
                          <div className="text-slate-300">
                            <span className="font-semibold text-white">{ev.event_type}</span> by {ev.annotator_id}
                            {ev.gt_identity_key ? ` -> ${ev.gt_identity_key}` : ''} · {ev.change_reason}
                          </div>
                          <span className="text-slate-500 shrink-0">{formatIsoTimestamp(ev.timestamp)}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </>
            )}
          </div>
        </div>
      )}

      {/* Freeze Confirmation Modal */}
      <ConfirmModal
        open={freezeConfirmOpen}
        title="Freeze Ground-Truth Dataset Revision?"
        description="Freezing locks this dataset revision permanently so evaluation metrics remain reproducible. Future edits will require creating a new DRAFT revision."
        confirmLabel="Freeze Immutable Revision"
        onCancel={() => setFreezeConfirmOpen(false)}
        onConfirm={handleFreezeDataset}
      />

      {/* Crop / Snapshot Zoom Modal */}
      {zoomImage && (
        <div
          className="fixed inset-0 z-50 bg-black/80 flex items-center justify-center p-4"
          onClick={() => setZoomImage(null)}
        >
          <div
            className="bg-slate-900 border border-slate-700 rounded-xl max-w-3xl w-full p-4 space-y-3"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between text-xs text-slate-200">
              <span>{zoomImage.caption}</span>
              <button type="button" onClick={() => setZoomImage(null)} className="p-1 text-slate-400 hover:text-white">
                <X className="w-4 h-4" />
              </button>
            </div>
            <img src={zoomImage.url} alt={zoomImage.caption} className="w-full max-h-[75vh] object-contain rounded" />
          </div>
        </div>
      )}
    </div>
  )
}

// frontend/src/components/identity/CandidateComparisonPanel.tsx
import React, { useMemo, useState } from 'react'
import {
  AlertTriangle,
  Check,
  Clock,
  Eye,
  Film,
  Grid,
  HelpCircle,
  Info,
  Loader2,
  Maximize2,
  ShieldAlert,
  UserPlus,
  X,
} from 'lucide-react'
import type {
  ContactSheetPageRecord,
  ContextSnapshotRecord,
  HumanReviewAction,
  PlayerRecord,
  ReconciliationCandidateDetailResponse,
  TeamRecord,
  TrackletEvidenceRecord,
} from '@/types'
import {
  buildEvidenceComparisonView,
  type ComparisonEvidenceCard,
  describeConflictCode,
  findClosestContextSnapshot,
  formatCandidateTypeLabel,
  formatGalleryTypeLabel,
  getSupportedActionsForCandidate,
} from '@/lib/reconciliationState'
import { ConfirmModal } from '@/components/ui/ConfirmModal'
import { StatusBadge } from '@/components/ui/StatusBadge'

interface CandidateComparisonPanelProps {
  detail: ReconciliationCandidateDetailResponse | null
  loadingDetail: boolean
  detailError: string | null
  evidenceLoading: boolean
  queryTrackEvidence: TrackletEvidenceRecord | null
  targetTrackEvidence: TrackletEvidenceRecord | null
  contextSnapshots: ContextSnapshotRecord[]
  contextSnapshotsLoading: boolean
  contactSheets: ContactSheetPageRecord[]
  contactSheetsTotal: number
  contactSheetsLoading: boolean
  onLoadContactSheets: (offset: number) => void
  isTrackAlreadyAssigned: boolean
  activePlayers: PlayerRecord[]
  teams: TeamRecord[]
  reviewerName: string
  submittingReview: boolean
  reviewError: string | null
  reviewSuccess: string | null
  onRetryDetail: () => void
  onSubmitReview: (params: {
    trackId: number
    action: HumanReviewAction
    candidateId?: string
    playerId?: string
    notes?: string
    acknowledgeOverlap: boolean
  }) => Promise<boolean>
}

const EvidenceImageTile: React.FC<{
  card: ComparisonEvidenceCard
  onZoom: (card: ComparisonEvidenceCard) => void
}> = ({ card, onZoom }) => {
  const [imgFailed, setImgFailed] = useState(false)

  return (
    <div className="bg-slate-950/80 border border-slate-800 rounded-lg p-2.5 space-y-2 text-[11px]">
      <div className="relative bg-slate-900 rounded overflow-hidden">
        {card.imageUrl && !imgFailed ? (
          <>
            <img
              src={card.imageUrl}
              alt={`${card.label} ${card.subtitle || ''}`}
              loading="lazy"
              onError={() => setImgFailed(true)}
              className="w-full h-36 object-contain bg-slate-900"
            />
            <button
              type="button"
              onClick={() => onZoom(card)}
              aria-label={`Zoom ${card.label}`}
              className="absolute top-1.5 right-1.5 p-1 rounded bg-slate-950/80 border border-slate-700 text-slate-200 hover:text-white hover:border-emerald-500/50"
            >
              <Maximize2 className="w-3 h-3" />
            </button>
          </>
        ) : (
          <div className="w-full h-36 flex flex-col items-center justify-center px-2 text-center text-slate-400 text-[10px] space-y-1">
            <ShieldAlert className="w-4 h-4 text-amber-400" />
            <span>{imgFailed ? 'Image failed to load' : 'No crop image available'}</span>
          </div>
        )}
      </div>

      <div className="space-y-0.5">
        <div className="flex items-center justify-between gap-1">
          <span className="font-semibold text-white truncate">{card.label}</span>
          {card.similarity != null && (
            <span className="font-mono text-sky-300 font-semibold tabular-nums">
              cos {card.similarity.toFixed(4)}
            </span>
          )}
        </div>
        <div className="text-slate-400 truncate tabular-nums">{card.subtitle || '—'}</div>
        <div className="text-[10px] text-slate-500 flex flex-wrap gap-x-2 tabular-nums">
          {card.timestampSeconds != null && (
            <span>
              t={card.timestampSeconds.toFixed(2)}s
              {card.timestampSource ? ` (${card.timestampSource})` : ''}
            </span>
          )}
          {card.bboxHeight != null && <span>h={Math.round(card.bboxHeight)}px</span>}
          {card.sharpness != null && <span>sharp={card.sharpness.toFixed(0)}</span>}
        </div>
        <div className="flex flex-wrap gap-1 pt-0.5">
          {card.comparisonMode && (
            <span className="px-1.5 py-0.5 rounded bg-slate-900 border border-slate-800 text-[10px] text-slate-300 font-mono">
              {card.comparisonMode}
            </span>
          )}
          {card.visibilityMaskStatus && (
            <span
              className={`px-1.5 py-0.5 rounded border text-[10px] font-mono ${
                card.visibilityMaskStatus === 'ALL_ZERO_UNAVAILABLE'
                  ? 'bg-amber-950/60 border-amber-800/60 text-amber-300'
                  : 'bg-slate-900 border-slate-800 text-slate-400'
              }`}
            >
              {card.visibilityMaskStatus}
            </span>
          )}
        </div>
      </div>
    </div>
  )
}

export const CandidateComparisonPanel: React.FC<CandidateComparisonPanelProps> = ({
  detail,
  loadingDetail,
  detailError,
  evidenceLoading,
  queryTrackEvidence,
  targetTrackEvidence,
  contextSnapshots,
  contextSnapshotsLoading,
  contactSheets,
  contactSheetsTotal,
  contactSheetsLoading,
  onLoadContactSheets,
  isTrackAlreadyAssigned,
  activePlayers,
  teams,
  reviewerName,
  submittingReview,
  reviewError,
  reviewSuccess,
  onRetryDetail,
  onSubmitReview,
}) => {
  const [notes, setNotes] = useState('')
  const [ackOverlap, setAckOverlap] = useState(false)
  const [zoomCard, setZoomCard] = useState<ComparisonEvidenceCard | null>(null)
  const [confirmDialog, setConfirmDialog] = useState<null | { action: 'confirm' | 'reject' | 'approve_resolved_canonical' }>(null)
  const [manualModal, setManualModal] = useState<null | { action: 'manual_assign' | 'reassign' }>(null)
  const [manualPlayerId, setManualPlayerId] = useState('')
  const [showContextStrip, setShowContextStrip] = useState(false)
  const [showContactSheets, setShowContactSheets] = useState(false)
  const [contactOffset, setContactOffset] = useState(0)

  const cand = detail?.candidate || null
  const capabilities = useMemo(
    () => getSupportedActionsForCandidate(cand, isTrackAlreadyAssigned),
    [cand, isTrackAlreadyAssigned]
  )

  const comparisonCards = useMemo(() => {
    if (!detail) return { queryItems: [], candidateItems: [] }
    return buildEvidenceComparisonView({
      detail,
      queryTrackEvidence,
      targetTrackEvidence,
    })
  }, [detail, queryTrackEvidence, targetTrackEvidence])

  const queryPrimaryTs = cand?.evidence_sample_refs?.[0]?.timestamp_seconds ?? null
  const closestSnapshot = useMemo(
    () => findClosestContextSnapshot(contextSnapshots, queryPrimaryTs),
    [contextSnapshots, queryPrimaryTs]
  )

  if (loadingDetail) {
    return (
      <section className="bg-slate-900/60 border border-slate-800 rounded-xl p-8 flex items-center justify-center gap-2 text-xs text-slate-400">
        <Loader2 className="w-4 h-4 animate-spin text-emerald-400" />
        Loading candidate detail and evidence comparison...
      </section>
    )
  }

  if (detailError) {
    return (
      <section className="bg-rose-500/10 border border-rose-500/30 rounded-xl p-5 flex items-center justify-between gap-3 text-xs">
        <div className="space-y-1">
          <div className="font-semibold text-rose-300">Failed to Load Candidate Detail</div>
          <p className="text-rose-200/80">{detailError}</p>
        </div>
        <button
          type="button"
          onClick={onRetryDetail}
          className="px-3.5 py-1.5 rounded-lg bg-rose-500 hover:bg-rose-600 text-slate-950 font-semibold"
        >
          Retry
        </button>
      </section>
    )
  }

  if (!detail || !cand) {
    return (
      <section className="bg-slate-900/60 border border-slate-800 rounded-xl p-8 text-center text-xs text-slate-400">
        Select a candidate row from the review table above to inspect side-by-side crops, temporal gaps, conflicts, and record a human decision.
      </section>
    )
  }

  const effectiveManualPlayerId = manualPlayerId || activePlayers[0]?.player_id || ''

  const executeConfirmDialog = async () => {
    if (!confirmDialog || submittingReview) return
    const isResolvedApprove = confirmDialog.action === 'approve_resolved_canonical'
    const actionToSubmit: HumanReviewAction = isResolvedApprove
      ? 'manual_assign'
      : confirmDialog.action === 'reject'
      ? 'reject'
      : 'confirm'
    const ok = await onSubmitReview({
      trackId: cand.source_track_id,
      action: actionToSubmit,
      candidateId: cand.candidate_id,
      playerId: isResolvedApprove
        ? cand.canonical_resolution?.resolved_player_id || undefined
        : cand.target_player_id || undefined,
      notes: notes.trim() || undefined,
      acknowledgeOverlap: ackOverlap,
    })
    if (ok) {
      setConfirmDialog(null)
      setNotes('')
      setAckOverlap(false)
    }
  }

  const executeManualModal = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!manualModal || !effectiveManualPlayerId || submittingReview) return
    const ok = await onSubmitReview({
      trackId: cand.source_track_id,
      action: manualModal.action,
      candidateId: cand.candidate_id,
      playerId: effectiveManualPlayerId,
      notes: notes.trim() || undefined,
      acknowledgeOverlap: ackOverlap,
    })
    if (ok) {
      setManualModal(null)
      setNotes('')
      setAckOverlap(false)
    }
  }

  return (
    <section className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 space-y-5">
      {/* Header Summary */}
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-800 pb-4">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-base font-bold text-white">
              Candidate Comparison: {cand.source_tracklet_id}
            </h2>
            <span className="text-slate-500">→</span>
            <span className="text-base font-bold text-emerald-300">
              {cand.target_player_name || cand.target_tracklet_id || 'Unresolved Target'}
            </span>
            <StatusBadge status={cand.candidate_type} />
            <StatusBadge status={cand.review_status || 'UNREVIEWED'} />
          </div>
          <p className="text-xs text-slate-400 tabular-nums">
            Candidate <span className="font-mono text-slate-300">{cand.candidate_id}</span> •{' '}
            Source Gallery: <strong className="text-slate-200">{formatGalleryTypeLabel(cand.source_gallery_type)}</strong> •{' '}
            Temporal Gap: <strong className="text-slate-200">{cand.temporal_gap_seconds != null ? `${cand.temporal_gap_seconds.toFixed(2)}s` : '—'}</strong> •{' '}
            Mode: <span className="font-mono text-slate-200">{cand.reconciliation_mode}</span>
          </p>
        </div>

        <div className="bg-slate-950/80 border border-slate-800 rounded-lg px-3 py-2 text-xs tabular-nums">
          <div className="text-[10px] text-slate-400 uppercase tracking-wide">
            Uncalibrated Swin6 Similarity (Not Probability)
          </div>
          <div className="flex flex-wrap gap-3 mt-0.5">
            <span className="text-sky-300 font-semibold">
              Cosine {cand.appearance_similarity.toFixed(4)}
            </span>
            {cand.best_exemplar_similarity != null && (
              <span className="text-slate-300">Best {cand.best_exemplar_similarity.toFixed(4)}</span>
            )}
            {cand.medoid_similarity != null && (
              <span className="text-slate-300">Medoid {cand.medoid_similarity.toFixed(4)}</span>
            )}
          </div>
        </div>
      </div>

      {/* Special ALL_ZERO_UNAVAILABLE Disclosure */}
      {cand.visibility_mask_status === 'ALL_ZERO_UNAVAILABLE' && (
        <div className="bg-amber-500/10 border border-amber-500/30 rounded-lg p-3 text-xs text-amber-200 flex items-start gap-2.5">
          <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
          <div className="space-y-0.5">
            <div className="font-semibold text-amber-100">
              Body-Part Visibility Unavailable (ALL_ZERO_UNAVAILABLE)
            </div>
            <p>
              Part-level visibility vectors are all zero in Swin6 outputs.{' '}
              {cand.used_unmasked_fallback
                ? 'Comparison used the unmasked full-part cosine fallback cleanly and did NOT treat zeros as visible parts.'
                : 'No body-part visibility weighting was applied.'}
            </p>
          </div>
        </div>
      )}

      {/* Split Evidence Comparison View (Responsive: stacks on mobile, side-by-side on desktop) */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {/* Left: Query Tracklet Evidence */}
        <div className="bg-slate-950/60 border border-slate-800 rounded-xl p-4 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h3 className="text-xs font-semibold text-white uppercase tracking-wide">
                Query Tracklet Evidence ({cand.source_tracklet_id})
              </h3>
              <p className="text-[11px] text-slate-400">
                Quality-gated crops extracted from Track #{cand.source_track_id}
              </p>
            </div>
            {evidenceLoading && <Loader2 className="w-4 h-4 animate-spin text-emerald-400" />}
          </div>

          {comparisonCards.queryItems.length > 0 ? (
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
              {comparisonCards.queryItems.map((card) => (
                <EvidenceImageTile key={card.key} card={card} onZoom={setZoomCard} />
              ))}
            </div>
          ) : (
            <div className="bg-slate-900/70 border border-slate-800 rounded-lg p-4 text-xs text-slate-400">
              No query evidence crop images available for {cand.source_tracklet_id} ({cand.evidence_quality_status}).
            </div>
          )}
        </div>

        {/* Right: Retrieved Candidate Evidence */}
        <div className="bg-slate-950/60 border border-slate-800 rounded-xl p-4 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h3 className="text-xs font-semibold text-white uppercase tracking-wide">
                Retrieved Candidate Evidence ({cand.target_player_name || cand.target_tracklet_id || 'Target'})
              </h3>
              <p className="text-[11px] text-slate-400">
                {formatGalleryTypeLabel(cand.source_gallery_type)} • Confirmed: {cand.confirmed_prototype_count} • Static Refs: {cand.static_reference_count}
              </p>
            </div>
            {cand.retrieved_after_short_window_expiry && (
              <span className="px-2 py-0.5 rounded bg-emerald-950/70 border border-emerald-700/60 text-emerald-300 text-[10px] font-medium">
                Persistent Gallery Recovery
              </span>
            )}
          </div>

          {comparisonCards.candidateItems.length > 0 ? (
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
              {comparisonCards.candidateItems.map((card) => (
                <EvidenceImageTile key={card.key} card={card} onZoom={setZoomCard} />
              ))}
            </div>
          ) : (
            <div className="bg-slate-900/70 border border-slate-800 rounded-lg p-4 text-xs text-slate-400">
              No visual candidate prototypes available for comparison.
            </div>
          )}
        </div>
      </div>

      {/* Section 5: Explanation & Conflict Panel */}
      <div className="bg-slate-950/70 border border-slate-800 rounded-xl p-4 space-y-3 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="font-semibold text-white flex items-center gap-1.5">
            <Info className="w-4 h-4 text-sky-400" />
            Candidate Explanation, Provenance & Conflicts
          </h3>
          <span className="text-[11px] font-mono text-slate-400">
            Method: {cand.comparison_method} • Checksum: {cand.model_provenance?.checkpoint_sha256?.slice(0, 12) || 'n/a'}
          </span>
        </div>

        {cand.inclusion_reasons?.length > 0 && (
          <div className="space-y-1">
            <div className="text-[11px] font-medium text-slate-300">Supporting Evidence</div>
            <ul className="list-disc list-inside text-slate-300 space-y-0.5">
              {cand.inclusion_reasons.map((r, i) => (
                <li key={i}>{r}</li>
              ))}
            </ul>
          </div>
        )}

        {cand.warnings?.length > 0 && (
          <div className="bg-amber-950/30 border border-amber-800/50 rounded-lg p-2.5 space-y-1 text-amber-200">
            <div className="font-semibold text-amber-100">Warnings</div>
            <ul className="list-disc list-inside space-y-0.5">
              {cand.warnings.map((w, i) => (
                <li key={i}>{w}</li>
              ))}
            </ul>
          </div>
        )}

        {detail.related_exclusions && detail.related_exclusions.length > 0 && (
          <div className="bg-rose-950/25 border border-rose-800/50 rounded-lg p-2.5 space-y-1 text-rose-200">
            <div className="font-semibold text-rose-100">
              Exclusions & Conflicts Recorded for {cand.source_tracklet_id} ({detail.related_exclusions.length})
            </div>
            <ul className="space-y-1">
              {detail.related_exclusions.map((ex, i) => (
                <li key={i} className="text-[11px]">
                  <span className="font-mono text-rose-300">{ex.exclusion_reason}</span>
                  {ex.target_id ? ` (${ex.target_id})` : ''}: {describeConflictCode(ex.exclusion_reason)}
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>

      {/* Prompt 03 Contextual Frames (Strict Non-Identity Labeling) & Contact Sheets */}
      <div className="flex flex-wrap items-center gap-2.5">
        <button
          type="button"
          onClick={() => setShowContextStrip((v) => !v)}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-700 hover:border-slate-600 bg-slate-950 text-xs text-slate-200"
        >
          <Film className="w-3.5 h-3.5 text-sky-400" />
          {showContextStrip ? 'Hide Match Context Snapshot' : 'Inspect Match Context Snapshot (Navigation Only)'}
        </button>
        <button
          type="button"
          onClick={() => {
            const next = !showContactSheets
            setShowContactSheets(next)
            if (next && contactSheets.length === 0) {
              onLoadContactSheets(0)
            }
          }}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-700 hover:border-slate-600 bg-slate-950 text-xs text-slate-200"
        >
          <Grid className="w-3.5 h-3.5 text-indigo-400" />
          {showContactSheets ? 'Hide Tracklet Contact Sheets' : 'Inspect Tracklet Contact Sheets'}
        </button>
      </div>

      {showContextStrip && (
        <div className="bg-slate-950/70 border border-slate-800 rounded-xl p-3.5 space-y-2 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="font-semibold text-white">
              Match Context Snapshot — Scene Navigation Only (NOT Player Identity Evidence)
            </div>
            <span className="text-[11px] text-amber-300">
              Full-frame context never acts as an identity vector or player reference
            </span>
          </div>
          {contextSnapshotsLoading ? (
            <div className="text-slate-400 flex items-center gap-2 py-2">
              <Loader2 className="w-3.5 h-3.5 animate-spin" /> Loading context snapshots...
            </div>
          ) : closestSnapshot && closestSnapshot.url ? (
            <div className="flex flex-col sm:flex-row items-start gap-3">
              <img
                src={closestSnapshot.url}
                alt={`Scene context frame ${closestSnapshot.frame_id}`}
                loading="lazy"
                className="w-64 rounded border border-slate-800 bg-slate-900"
              />
              <div className="text-[11px] text-slate-400 space-y-1 tabular-nums">
                <div>Nearest Frame: <strong className="text-white">#{closestSnapshot.frame_id}</strong></div>
                <div>Timestamp: <strong className="text-white">{closestSnapshot.timestamp_seconds.toFixed(2)}s</strong> ({closestSnapshot.timestamp_source})</div>
                <div>Total Periodic Snapshots Captured: {contextSnapshots.filter((s) => s.capture_status === 'CAPTURED').length}</div>
              </div>
            </div>
          ) : (
            <p className="text-slate-400">No periodic full-frame context snapshots available for this job.</p>
          )}
        </div>
      )}

      {showContactSheets && (
        <div className="bg-slate-950/70 border border-slate-800 rounded-xl p-3.5 space-y-3 text-xs">
          <div className="flex items-center justify-between">
            <div className="font-semibold text-white">
              Tracklet Evidence Contact Sheets ({contactSheetsTotal} page(s))
            </div>
            {contactSheetsTotal > 4 && (
              <div className="flex items-center gap-1.5 text-[11px]">
                <button
                  type="button"
                  disabled={contactOffset === 0 || contactSheetsLoading}
                  onClick={() => {
                    const next = Math.max(0, contactOffset - 4)
                    setContactOffset(next)
                    onLoadContactSheets(next)
                  }}
                  className="px-2 py-1 rounded border border-slate-800 bg-slate-900 disabled:opacity-40"
                >
                  Prev Sheets
                </button>
                <button
                  type="button"
                  disabled={contactOffset + 4 >= contactSheetsTotal || contactSheetsLoading}
                  onClick={() => {
                    const next = contactOffset + 4
                    setContactOffset(next)
                    onLoadContactSheets(next)
                  }}
                  className="px-2 py-1 rounded border border-slate-800 bg-slate-900 disabled:opacity-40"
                >
                  Next Sheets
                </button>
              </div>
            )}
          </div>
          {contactSheetsLoading ? (
            <div className="text-slate-400 flex items-center gap-2 py-2">
              <Loader2 className="w-3.5 h-3.5 animate-spin" /> Loading contact sheet pages...
            </div>
          ) : contactSheets.length > 0 ? (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {contactSheets.map((pg) => (
                <div key={pg.page_number} className="bg-slate-900/70 border border-slate-800 rounded-lg p-2 space-y-1.5">
                  <div className="flex items-center justify-between text-[11px] text-slate-300">
                    <span>Page #{pg.page_number} ({pg.tracklet_ids.length} tracklets)</span>
                    {pg.url && (
                      <a
                        href={pg.url}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1 text-emerald-300 hover:underline"
                      >
                        <Eye className="w-3 h-3" /> Open Full Sheet
                      </a>
                    )}
                  </div>
                  {pg.url ? (
                    <img
                      src={pg.url}
                      alt={`Contact sheet page ${pg.page_number}`}
                      loading="lazy"
                      className="w-full rounded border border-slate-800"
                    />
                  ) : (
                    <div className="text-[11px] text-slate-400">Contact sheet unavailable (stale or uninitialized).</div>
                  )}
                </div>
              ))}
            </div>
          ) : (
            <p className="text-slate-400">No evidence contact sheets published for this job yet.</p>
          )}
        </div>
      )}

      {/* Section 6: Human Review Decision Bar */}
      <div className="border-t border-slate-800 pt-4 space-y-3">
        {reviewError && (
          <div className="bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs px-3.5 py-2.5 rounded-lg">
            Review Failed (state preserved safely): {reviewError}
          </div>
        )}
        {reviewSuccess && (
          <div className="bg-emerald-500/10 border border-emerald-500/30 text-emerald-300 text-xs px-3.5 py-2.5 rounded-lg">
            {reviewSuccess}
          </div>
        )}

        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 items-center">
          <div className="md:col-span-2">
            <label className="block text-[11px] text-slate-400 mb-1">
              Reviewer Decision Notes <span className="text-slate-500">(optional, saved in audit history)</span>
            </label>
            <input
              type="text"
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="Explain visual match confirmation, mismatch, or kit occlusion..."
              className="w-full px-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-xs text-white placeholder:text-slate-600"
            />
          </div>
          <label className="inline-flex items-center gap-2 text-xs text-slate-300 cursor-pointer md:pt-5">
            <input
              type="checkbox"
              checked={ackOverlap}
              onChange={(e) => setAckOverlap(e.target.checked)}
              className="accent-amber-500"
            />
            Acknowledge temporal frame overlap
          </label>
        </div>

        {capabilities.confirmDisabledReason && (
          <div className="text-[11px] text-slate-400 bg-slate-950/70 border border-slate-800 rounded-lg px-3 py-2">
            <strong className="text-slate-300">Note on Confirm Action:</strong> {capabilities.confirmDisabledReason}
          </div>
        )}

        {cand.candidate_type === 'TRACKLET_REAPPEARANCE_CANDIDATE' && cand.canonical_resolution && (
          <div
            className={`rounded-lg p-3 border text-xs space-y-2 ${
              cand.canonical_resolution.eligible_for_canonical_assignment
                ? 'bg-emerald-950/30 border-emerald-700/50 text-emerald-100'
                : 'bg-amber-950/30 border-amber-800/50 text-amber-100'
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="font-semibold flex items-center gap-1.5">
                <UserPlus className="w-4 h-4 text-emerald-400 shrink-0" />
                Long-Gap Tracklet-to-Canonical Resolution
              </div>
              <StatusBadge status={cand.canonical_resolution.resolution_status} />
            </div>

            {cand.canonical_resolution.eligible_for_canonical_assignment ? (
              <div className="space-y-1.5 text-[11px]">
                <p>
                  Retrieved earlier tracklet <strong>{cand.canonical_resolution.anchor_tracklet_id || cand.target_tracklet_id}</strong> is
                  human-verified as{' '}
                  <strong className="text-white">
                    {cand.canonical_resolution.resolved_player_name}
                    {cand.canonical_resolution.resolved_jersey_number ? ` #${cand.canonical_resolution.resolved_jersey_number}` : ''}
                  </strong>{' '}
                  ({cand.canonical_resolution.resolved_team_name || cand.canonical_resolution.resolved_team_id}) via review{' '}
                  <code className="text-emerald-300">{cand.canonical_resolution.anchor_review_id}</code> ({cand.canonical_resolution.anchor_lifecycle_state}).
                </p>
                <div className="flex flex-wrap gap-x-4 gap-y-1 text-slate-300 tabular-nums">
                  <span>Gap: <strong>{cand.temporal_gap_seconds != null ? `${cand.temporal_gap_seconds.toFixed(2)}s` : '—'}</strong></span>
                  <span>Cosine: <strong>{cand.appearance_similarity.toFixed(4)}</strong></span>
                  {cand.best_exemplar_similarity != null && (
                    <span>Best: <strong>{cand.best_exemplar_similarity.toFixed(4)}</strong></span>
                  )}
                  {cand.medoid_similarity != null && (
                    <span>Medoid: <strong>{cand.medoid_similarity.toFixed(4)}</strong></span>
                  )}
                  <span>Ambiguous: <strong>{cand.ambiguity_flag ? 'Yes' : 'No'}</strong></span>
                </div>
                <p className="text-slate-400">
                  Manual confirmation is required before {cand.source_tracklet_id} receives canonical player{' '}
                  <code>{cand.canonical_resolution.resolved_player_id}</code>. Similarity scores are uncalibrated (`MatchCalibrator = NOT_CALIBRATED`, `SHADOW_MODE = True`).
                </p>
              </div>
            ) : (
              <div className="space-y-1 text-[11px]">
                <p>
                  {capabilities.resolvedCanonicalDisabledReason ||
                    `Canonical target not eligible (${cand.canonical_resolution.resolution_status}).`}
                </p>
                {cand.canonical_resolution.overlapping_tracklets?.length > 0 && (
                  <div className="text-rose-200">
                    Conflicting verified tracklets on target player:{' '}
                    {cand.canonical_resolution.overlapping_tracklets
                      .map((o) => `${o.tracklet_id} (${o.overlap_frames} overlapping fr)`)
                      .join(', ')}
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        <div className="flex flex-wrap items-center gap-2.5">
          {capabilities.canApproveResolvedCanonical && cand.canonical_resolution && (
            <button
              type="button"
              disabled={submittingReview}
              onClick={() => setConfirmDialog({ action: 'approve_resolved_canonical' })}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold text-xs disabled:opacity-40"
            >
              <Check className="w-3.5 h-3.5" />
              Approve &amp; Assign to {cand.canonical_resolution.resolved_player_name}
              {cand.canonical_resolution.resolved_jersey_number ? ` #${cand.canonical_resolution.resolved_jersey_number}` : ''}
            </button>
          )}

          {capabilities.canConfirm && (
            <button
              type="button"
              disabled={submittingReview}
              onClick={() => setConfirmDialog({ action: 'confirm' })}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold text-xs disabled:opacity-40"
            >
              <Check className="w-3.5 h-3.5" />
              Confirm Association ({cand.target_player_name || cand.target_player_id})
            </button>
          )}

          {capabilities.canReject && (
            <button
              type="button"
              disabled={submittingReview}
              onClick={() => setConfirmDialog({ action: 'reject' })}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg border border-rose-500/40 bg-rose-950/30 hover:bg-rose-950/60 text-rose-200 font-semibold text-xs disabled:opacity-40"
            >
              <X className="w-3.5 h-3.5" />
              Reject Candidate
            </button>
          )}

          {capabilities.canManualAssign && (
            <button
              type="button"
              disabled={submittingReview || activePlayers.length === 0}
              onClick={() => setManualModal({ action: 'manual_assign' })}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-sky-500/15 border border-sky-500/30 hover:bg-sky-500/25 text-sky-300 font-medium text-xs disabled:opacity-40"
            >
              <UserPlus className="w-3.5 h-3.5" />
              Assign Roster Player
            </button>
          )}

          {capabilities.canReassign && (
            <button
              type="button"
              disabled={submittingReview || activePlayers.length === 0}
              onClick={() => setManualModal({ action: 'reassign' })}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-sky-500/15 border border-sky-500/30 hover:bg-sky-500/25 text-sky-300 font-medium text-xs disabled:opacity-40"
            >
              <UserPlus className="w-3.5 h-3.5" />
              Reassign Identity
            </button>
          )}

          <button
            type="button"
            disabled={submittingReview}
            onClick={() =>
              onSubmitReview({
                trackId: cand.source_track_id,
                action: 'mark_unknown',
                notes: notes.trim() || undefined,
                acknowledgeOverlap: ackOverlap,
              })
            }
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-amber-500/10 border border-amber-500/30 hover:bg-amber-500/20 text-amber-300 font-medium text-xs disabled:opacity-40"
          >
            <HelpCircle className="w-3.5 h-3.5" />
            Mark Unknown
          </button>

          <button
            type="button"
            disabled={submittingReview}
            onClick={() =>
              onSubmitReview({
                trackId: cand.source_track_id,
                action: 'defer',
                notes: notes.trim() || undefined,
                acknowledgeOverlap: ackOverlap,
              })
            }
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg border border-slate-700 hover:border-slate-600 text-slate-300 font-medium text-xs disabled:opacity-40"
          >
            <Clock className="w-3.5 h-3.5" />
            Defer Review
          </button>
        </div>
      </div>

      {/* Explicit Confirmation Modal for Consequential Confirm / Reject */}
      <ConfirmModal
        open={confirmDialog !== null}
        danger={confirmDialog?.action === 'reject'}
        loading={submittingReview}
        title={
          confirmDialog?.action === 'approve_resolved_canonical'
            ? `Approve Long-Gap Canonical Mapping — ${cand.source_tracklet_id} → ${
                cand.canonical_resolution?.resolved_player_name || cand.canonical_resolution?.resolved_player_id
              }`
            : confirmDialog?.action === 'confirm'
            ? `Confirm Association — ${cand.source_tracklet_id} → ${cand.target_player_name || cand.target_player_id}`
            : `Reject Candidate — ${cand.candidate_id}`
        }
        description={
          confirmDialog?.action === 'approve_resolved_canonical'
            ? `Reviewer (${reviewerName}) will manually assign ${cand.source_tracklet_id} to canonical player ${
                cand.canonical_resolution?.resolved_player_name || cand.canonical_resolution?.resolved_player_id
              } (${cand.canonical_resolution?.resolved_team_name || 'team'}), anchored via verified earlier tracklet ${
                cand.target_tracklet_id
              } (review ${cand.canonical_resolution?.anchor_review_id || 'verified'}, gap=${
                cand.temporal_gap_seconds != null ? `${cand.temporal_gap_seconds.toFixed(2)}s` : 'n/a'
              }, uncalibrated cosine=${cand.appearance_similarity.toFixed(4)}). Records manual_assign with full audit history and refreshes PlayerIdentityMemory while keeping Stage 9 tracking IDs intact.`
            : confirmDialog?.action === 'confirm'
            ? `Reviewer (${reviewerName}) will confirm that ${cand.source_tracklet_id} belongs to roster player ${
                cand.target_player_name || cand.target_player_id
              } (${formatCandidateTypeLabel(cand.candidate_type)}, uncalibrated cosine=${cand.appearance_similarity.toFixed(
                4
              )}). This persists an immutable review event and refreshes identity memory without modifying Stage 1–9 tracking IDs.`
            : `Reviewer (${reviewerName}) will reject ${cand.candidate_id} (${
                cand.target_player_id
                  ? `adding cannot-link history between ${cand.source_tracklet_id} and ${cand.target_player_name || cand.target_player_id}`
                  : `recording rejection of ${cand.target_tracklet_id || 'candidate'} in audit history`
              }) and refresh identity memory.`
        }
        confirmLabel={
          confirmDialog?.action === 'approve_resolved_canonical'
            ? 'Approve & Assign Player'
            : confirmDialog?.action === 'confirm'
            ? 'Confirm Association'
            : 'Reject Candidate'
        }
        onCancel={() => setConfirmDialog(null)}
        onConfirm={executeConfirmDialog}
      />

      {/* Roster Manual Assign / Reassign Modal */}
      {manualModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4" role="dialog" aria-modal="true">
          <div className="bg-slate-900 border border-slate-800 rounded-xl w-full max-w-md shadow-2xl">
            <div className="flex items-center justify-between px-5 py-4 border-b border-slate-800">
              <h3 className="text-sm font-semibold text-white">
                {manualModal.action === 'reassign' ? 'Reassign Identity' : 'Assign Roster Player'} — {cand.source_tracklet_id}
              </h3>
              <button
                type="button"
                onClick={() => setManualModal(null)}
                className="p-1 text-slate-400 hover:text-white"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <form onSubmit={executeManualModal} className="p-5 space-y-4">
              <label className="block text-xs font-medium text-slate-300">
                Select Active Roster Player
                <select
                  required
                  value={effectiveManualPlayerId}
                  onChange={(e) => setManualPlayerId(e.target.value)}
                  className="mt-1.5 w-full px-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-xs text-white"
                >
                  {activePlayers.map((p) => {
                    const team = teams.find((t) => t.team_id === p.team_id)
                    return (
                      <option key={p.player_id} value={p.player_id}>
                        {p.player_name} {p.jersey_number ? `(#${p.jersey_number})` : ''} — {team?.team_name || p.team_id}
                      </option>
                    )
                  })}
                </select>
              </label>
              <div className="flex justify-end gap-2.5 pt-2 border-t border-slate-800">
                <button
                  type="button"
                  onClick={() => setManualModal(null)}
                  className="px-3.5 py-1.5 rounded-lg border border-slate-700 text-slate-300 text-xs"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={submittingReview || !effectiveManualPlayerId}
                  className="px-3.5 py-1.5 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold text-xs disabled:opacity-45"
                >
                  {submittingReview ? 'Saving...' : manualModal.action === 'reassign' ? 'Confirm Reassignment' : 'Assign Player'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Crop Zoom Lightbox */}
      {zoomCard && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/85 p-4"
          role="dialog"
          aria-modal="true"
          onClick={() => setZoomCard(null)}
        >
          <div
            className="bg-[#0C1320] border border-slate-700 rounded-xl max-w-2xl w-full p-4 space-y-3"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-slate-800 pb-2">
              <div className="text-sm font-semibold text-white">
                {zoomCard.label} — {zoomCard.subtitle}
              </div>
              <button
                type="button"
                onClick={() => setZoomCard(null)}
                aria-label="Close image zoom"
                className="p-1 text-slate-400 hover:text-white"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            {zoomCard.imageUrl && (
              <img
                src={zoomCard.imageUrl}
                alt={zoomCard.label}
                className="w-full max-h-[65vh] object-contain bg-slate-950 rounded-lg"
              />
            )}
            <div className="text-xs text-slate-400 flex flex-wrap gap-3 tabular-nums">
              {zoomCard.frameId != null && <span>Frame #{zoomCard.frameId}</span>}
              {zoomCard.timestampSeconds != null && <span>Media Time {zoomCard.timestampSeconds.toFixed(3)}s</span>}
              {zoomCard.similarity != null && <span className="text-sky-300">Cosine {zoomCard.similarity.toFixed(4)}</span>}
              {zoomCard.cropDigest && <span className="font-mono text-[10px]">sha256:{zoomCard.cropDigest.slice(0, 12)}</span>}
            </div>
          </div>
        </div>
      )}
    </section>
  )
}

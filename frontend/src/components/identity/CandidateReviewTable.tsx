// frontend/src/components/identity/CandidateReviewTable.tsx
import React from 'react'
import {
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  FilterX,
  Loader2,
  ShieldAlert,
} from 'lucide-react'
import type { ReconciliationCandidate } from '@/types'
import { computePagination } from '@/lib/trackletState'
import {
  formatCandidateTypeLabel,
  RECONCILIATION_CANDIDATE_TYPE_OPTIONS,
  RECONCILIATION_REVIEW_STATUS_OPTIONS,
  type ReconciliationViewState,
} from '@/lib/reconciliationState'
import { StatusBadge } from '@/components/ui/StatusBadge'

interface CandidateReviewTableProps {
  viewState: ReconciliationViewState
  error: string | null
  candidates: ReconciliationCandidate[]
  total: number
  limit: number
  offset: number
  selectedCandidateId: string | null
  trackletFilter: string
  candidateTypeFilter: string
  reviewStatusFilter: string
  eligibleOnly: boolean
  hasConflictFilter: string // 'all' | 'true' | 'false'
  onTrackletFilterChange: (val: string) => void
  onCandidateTypeChange: (val: string) => void
  onReviewStatusChange: (val: string) => void
  onEligibleOnlyChange: (val: boolean) => void
  onHasConflictChange: (val: string) => void
  onClearFilters: () => void
  onOffsetChange: (nextOffset: number) => void
  onSelectCandidate: (candidate: ReconciliationCandidate) => void
  onRetry: () => void
}

export const CandidateReviewTable: React.FC<CandidateReviewTableProps> = ({
  viewState,
  error,
  candidates,
  total,
  limit,
  offset,
  selectedCandidateId,
  trackletFilter,
  candidateTypeFilter,
  reviewStatusFilter,
  eligibleOnly,
  hasConflictFilter,
  onTrackletFilterChange,
  onCandidateTypeChange,
  onReviewStatusChange,
  onEligibleOnlyChange,
  onHasConflictChange,
  onClearFilters,
  onOffsetChange,
  onSelectCandidate,
  onRetry,
}) => {
  const pagination = computePagination(total, limit, offset)
  const filtersActive =
    Boolean(trackletFilter.trim()) ||
    candidateTypeFilter !== 'all' ||
    reviewStatusFilter !== 'all' ||
    eligibleOnly ||
    hasConflictFilter !== 'all'

  return (
    <section className="bg-slate-900/60 border border-slate-800 rounded-xl p-4 space-y-4">
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-white">
            Candidate Review Queue ({total})
          </h2>
          {total > 0 && (
            <p className="text-[11px] text-slate-400 tabular-nums">
              Showing {pagination.startRecord}–{pagination.endRecord} of {pagination.total} • Ordered by backend deterministic ranking
            </p>
          )}
        </div>

        {/* Filter Controls */}
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <input
            type="text"
            value={trackletFilter}
            onChange={(e) => onTrackletFilterChange(e.target.value)}
            placeholder="Filter query tracklet (e.g. trk_0005)"
            aria-label="Filter by query tracklet ID"
            className="px-2.5 py-1.5 bg-slate-950 border border-slate-800 rounded-lg text-xs text-white placeholder:text-slate-600 w-48 font-mono"
          />
          <select
            value={candidateTypeFilter}
            onChange={(e) => onCandidateTypeChange(e.target.value)}
            aria-label="Filter by candidate type"
            className="px-2.5 py-1.5 bg-slate-950 border border-slate-800 rounded-lg text-xs text-slate-200"
          >
            {RECONCILIATION_CANDIDATE_TYPE_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
          <select
            value={reviewStatusFilter}
            onChange={(e) => onReviewStatusChange(e.target.value)}
            aria-label="Filter by review status"
            className="px-2.5 py-1.5 bg-slate-950 border border-slate-800 rounded-lg text-xs text-slate-200"
          >
            {RECONCILIATION_REVIEW_STATUS_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
          <select
            value={hasConflictFilter}
            onChange={(e) => onHasConflictChange(e.target.value)}
            aria-label="Filter by conflict status"
            className="px-2.5 py-1.5 bg-slate-950 border border-slate-800 rounded-lg text-xs text-slate-200"
          >
            <option value="all">All Conflict States</option>
            <option value="true">Conflicts Only</option>
            <option value="false">No Conflicts</option>
          </select>
          <label className="inline-flex items-center gap-1.5 px-2 py-1.5 bg-slate-950 border border-slate-800 rounded-lg text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={eligibleOnly}
              onChange={(e) => onEligibleOnlyChange(e.target.checked)}
              className="accent-emerald-500"
            />
            Eligible Only
          </label>
          {filtersActive && (
            <button
              type="button"
              onClick={onClearFilters}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-slate-700 hover:border-slate-600 text-slate-200"
            >
              <FilterX className="w-3.5 h-3.5" />
              Clear Filters
            </button>
          )}
        </div>
      </div>

      {/* Distinct Explicit View States */}
      {viewState === 'loading' ? (
        <div className="flex items-center justify-center py-12 text-slate-400 gap-2 text-xs">
          <Loader2 className="w-4 h-4 animate-spin text-emerald-400" />
          Loading reconciliation candidates...
        </div>
      ) : viewState === 'error' ? (
        <div className="bg-rose-500/10 border border-rose-500/30 rounded-lg p-5 flex flex-wrap items-center justify-between gap-3">
          <div className="text-xs space-y-1">
            <div className="font-semibold text-rose-300">Failed to Load Reconciliation Data</div>
            <p className="text-rose-200/80">{error || 'Unexpected API error.'}</p>
          </div>
          <button
            type="button"
            onClick={onRetry}
            className="px-3.5 py-1.5 rounded-lg bg-rose-500 hover:bg-rose-600 text-slate-950 font-semibold text-xs"
          >
            Retry
          </button>
        </div>
      ) : viewState === 'corrupt' ? (
        <div className="bg-rose-950/30 border border-rose-700/60 rounded-lg p-5 flex items-start gap-3 text-xs text-rose-200">
          <ShieldAlert className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <div className="font-semibold text-white">Corrupt Reconciliation Artifacts</div>
            <p>
              Persisted candidate or manifest checksum verification failed. Force a fresh shadow-mode reconciliation run from the backend controls above rather than trusting partial data.
            </p>
          </div>
        </div>
      ) : viewState === 'memory_uninitialized' || viewState === 'memory_not_ready' ? (
        <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-6 text-xs text-slate-300 space-y-1.5">
          <div className="font-semibold text-amber-300">
            {viewState === 'memory_uninitialized'
              ? 'Identity Memory Has Not Been Initialized Yet'
              : 'Identity Memory Requires Rebuild'}
          </div>
          <p className="text-slate-400">
            Generate tracklet crops and evidence samples first (top-right button) so verified Stage 2b embeddings and Prompt 04 memory prototypes exist before running reconciliation.
          </p>
        </div>
      ) : viewState === 'reconciliation_uninitialized' ? (
        <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-6 text-xs text-slate-300 space-y-1.5">
          <div className="font-semibold text-white">No Shadow-Mode Reconciliation Run Exists for This Job Yet</div>
          <p className="text-slate-400">
            Select <span className="font-mono text-slate-200">CAUSAL</span> (default) or <span className="font-mono text-slate-200">RETROSPECTIVE</span> in the panel above and click <strong>Run Shadow Reconciliation</strong>.
          </p>
        </div>
      ) : candidates.length === 0 ? (
        <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-6 text-center space-y-2 text-xs">
          <p className="text-slate-300">No reconciliation candidates match the current run output or filters.</p>
          {filtersActive && (
            <button
              type="button"
              onClick={onClearFilters}
              className="px-3 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 font-medium"
            >
              Reset Candidate Filters
            </button>
          )}
        </div>
      ) : (
        <>
          <div className="overflow-x-auto border border-slate-800 rounded-lg">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-950 text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2.5 px-3">Rank / ID</th>
                  <th className="py-2.5 px-3">Query Tracklet</th>
                  <th className="py-2.5 px-3">Retrieved Candidate</th>
                  <th className="py-2.5 px-3">Category & Source</th>
                  <th className="py-2.5 px-3">Gap (s)</th>
                  <th className="py-2.5 px-3">Cosine Evidence</th>
                  <th className="py-2.5 px-3">Flags / Review</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {candidates.map((cand) => {
                  const selected = cand.candidate_id === selectedCandidateId
                  const hasConflict = Boolean(cand.conflict_flags?.length || cand.cannot_link_blocked)
                  return (
                    <tr
                      key={cand.candidate_id}
                      onClick={() => onSelectCandidate(cand)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault()
                          onSelectCandidate(cand)
                        }
                      }}
                      tabIndex={0}
                      role="button"
                      aria-pressed={selected}
                      className={`cursor-pointer transition-colors ${
                        selected
                          ? 'bg-emerald-500/10 hover:bg-emerald-500/15'
                          : 'bg-slate-950/40 hover:bg-slate-900/80'
                      }`}
                    >
                      <td className="py-2.5 px-3 align-top tabular-nums">
                        <div className="font-semibold text-white">#{cand.candidate_rank}</div>
                        <div className="font-mono text-[10px] text-slate-500 max-w-[125px] truncate" title={cand.candidate_id}>
                          {cand.candidate_id}
                        </div>
                      </td>
                      <td className="py-2.5 px-3 align-top tabular-nums">
                        <div className="font-semibold text-white">{cand.source_tracklet_id}</div>
                        <div className="text-[11px] text-slate-400">
                          Track #{cand.source_track_id} • {cand.evidence_quality_status}
                        </div>
                      </td>
                      <td className="py-2.5 px-3 align-top">
                        {cand.target_player_id ? (
                          <div>
                            <div className="font-semibold text-white">
                              {cand.target_player_name || cand.target_player_id}
                            </div>
                            <div className="text-[11px] text-slate-400 font-mono">
                              {cand.target_player_id}
                              {cand.target_team_name ? ` • ${cand.target_team_name}` : ''}
                            </div>
                          </div>
                        ) : (
                          <div>
                            <div className="font-semibold text-sky-300">
                              {cand.target_tracklet_id || 'Unresolved'}
                            </div>
                            <div className="text-[11px] text-slate-400">
                              Canonical player: <span className="font-mono">null</span> (unverified)
                            </div>
                          </div>
                        )}
                      </td>
                      <td className="py-2.5 px-3 align-top space-y-1">
                        <div>
                          <StatusBadge status={cand.candidate_type} />
                        </div>
                        <div className="text-[11px] text-slate-400">{cand.source_gallery_type}</div>
                      </td>
                      <td className="py-2.5 px-3 align-top tabular-nums">
                        <div className="text-slate-200 font-medium">
                          {cand.temporal_gap_seconds != null ? `${cand.temporal_gap_seconds.toFixed(2)}s` : '—'}
                        </div>
                        {cand.retrieved_after_short_window_expiry && (
                          <div className="text-[10px] text-emerald-300 mt-0.5">Post-expiry memory</div>
                        )}
                      </td>
                      <td className="py-2.5 px-3 align-top tabular-nums">
                        <div className="text-sky-300 font-semibold">
                          cosine {cand.appearance_similarity.toFixed(4)}
                        </div>
                        <div className="text-[10px] text-slate-400">
                          {cand.best_exemplar_similarity != null ? `best ${cand.best_exemplar_similarity.toFixed(4)}` : ''}
                          {cand.medoid_similarity != null ? ` • medoid ${cand.medoid_similarity.toFixed(4)}` : ''}
                        </div>
                        <div className="text-[10px] text-slate-500">
                          {cand.valid_sample_count} sample(s) vs {cand.prototype_count} proto(s)
                        </div>
                      </td>
                      <td className="py-2.5 px-3 align-top space-y-1">
                        <div>
                          <StatusBadge status={cand.review_status || 'UNREVIEWED'} />
                        </div>
                        <div className="flex flex-wrap gap-1">
                          {cand.ambiguity_flag && (
                            <span className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded bg-amber-950/70 text-amber-300 border border-amber-800/60 text-[10px]">
                              <AlertTriangle className="w-2.5 h-2.5" />
                              Ambiguous
                            </span>
                          )}
                          {hasConflict && (
                            <span className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded bg-rose-950/70 text-rose-300 border border-rose-800/60 text-[10px]">
                              Conflict
                            </span>
                          )}
                          {!cand.eligible && (
                            <span className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-400 text-[10px]">
                              Ineligible
                            </span>
                          )}
                        </div>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>

          {pagination.totalPages > 1 && (
            <div className="flex items-center justify-between gap-2 pt-1 text-[11px] text-slate-300">
              <span className="tabular-nums">
                Page {pagination.currentPage} / {pagination.totalPages} • {formatCandidateTypeLabel(candidateTypeFilter === 'all' ? 'All Candidates' : candidateTypeFilter)}
              </span>
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  disabled={!pagination.hasPrev}
                  onClick={() => onOffsetChange(0)}
                  className="px-2 py-1 rounded border border-slate-800 bg-slate-950 hover:border-slate-700 disabled:opacity-40"
                >
                  First
                </button>
                <button
                  type="button"
                  disabled={!pagination.hasPrev}
                  onClick={() => onOffsetChange(pagination.prevOffset)}
                  className="px-2 py-1 rounded border border-slate-800 bg-slate-950 hover:border-slate-700 disabled:opacity-40 inline-flex items-center gap-0.5"
                >
                  <ChevronLeft className="w-3 h-3" />
                  Prev
                </button>
                <button
                  type="button"
                  disabled={!pagination.hasNext}
                  onClick={() => onOffsetChange(pagination.nextOffset)}
                  className="px-2 py-1 rounded border border-slate-800 bg-slate-950 hover:border-slate-700 disabled:opacity-40 inline-flex items-center gap-0.5"
                >
                  Next
                  <ChevronRight className="w-3 h-3" />
                </button>
                <button
                  type="button"
                  disabled={!pagination.hasNext}
                  onClick={() => onOffsetChange(pagination.lastPageOffset)}
                  className="px-2 py-1 rounded border border-slate-800 bg-slate-950 hover:border-slate-700 disabled:opacity-40"
                >
                  Last
                </button>
              </div>
            </div>
          )}
        </>
      )}
    </section>
  )
}

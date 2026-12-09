// frontend/src/lib/trackletState.ts
import type { AnalysisSummary, CanonicalPlayerMappingResponse, Tracklet } from '../types'

export const DEFAULT_TRACKLET_PAGE_SIZE = 50

export const LIFECYCLE_STATE_OPTIONS: Array<{ value: string; label: string }> = [
  { value: 'all', label: 'All Lifecycle States' },
  { value: 'CANDIDATE_AVAILABLE', label: 'Candidate Proposed' },
  { value: 'UNREVIEWED', label: 'Unreviewed' },
  { value: 'CONFIRMED', label: 'Confirmed' },
  { value: 'MANUALLY_ASSIGNED', label: 'Manual Assigned' },
  { value: 'REJECTED', label: 'Rejected' },
  { value: 'UNKNOWN', label: 'Unknown' },
  { value: 'DEFERRED', label: 'Deferred' },
]

export const REVIEW_ACTION_FILTER_OPTIONS: Array<{ value: string; label: string }> = [
  { value: 'all', label: 'All Review Actions' },
  { value: 'pending', label: 'Pending Review' },
  { value: 'confirm', label: 'Confirmed Action' },
  { value: 'manual_assign', label: 'Manual Assigned' },
  { value: 'reassign', label: 'Reassigned' },
  { value: 'reject', label: 'Rejected Action' },
  { value: 'mark_unknown', label: 'Marked Unknown' },
  { value: 'unresolved', label: 'Unresolved (Legacy)' },
  { value: 'defer', label: 'Deferred' },
]

export type WorkspaceTrackletViewState =
  | 'loading'
  | 'error'
  | 'no_cv_analysis'
  | 'identity_uninitialized'
  | 'filtered_empty'
  | 'ready'

export interface PaginationSummary {
  total: number
  limit: number
  offset: number
  currentPage: number
  totalPages: number
  startRecord: number
  endRecord: number
  hasPrev: boolean
  hasNext: boolean
  prevOffset: number
  nextOffset: number
  lastPageOffset: number
}

export function computePagination(
  total: number,
  limit: number = DEFAULT_TRACKLET_PAGE_SIZE,
  offset: number = 0
): PaginationSummary {
  const safeLimit = Math.max(1, Math.floor(limit || DEFAULT_TRACKLET_PAGE_SIZE))
  const safeTotal = Math.max(0, Math.floor(total || 0))
  const totalPages = Math.max(1, Math.ceil(safeTotal / safeLimit))
  const lastPageOffset = Math.max(0, (totalPages - 1) * safeLimit)
  const clampedOffset = safeTotal === 0 ? 0 : Math.min(Math.max(0, Math.floor(offset || 0)), lastPageOffset)
  const currentPage = Math.floor(clampedOffset / safeLimit) + 1
  const startRecord = safeTotal === 0 ? 0 : clampedOffset + 1
  const endRecord = safeTotal === 0 ? 0 : Math.min(safeTotal, clampedOffset + safeLimit)
  return {
    total: safeTotal,
    limit: safeLimit,
    offset: clampedOffset,
    currentPage,
    totalPages,
    startRecord,
    endRecord,
    hasPrev: clampedOffset > 0,
    hasNext: clampedOffset + safeLimit < safeTotal,
    prevOffset: Math.max(0, clampedOffset - safeLimit),
    nextOffset: Math.min(lastPageOffset, clampedOffset + safeLimit),
    lastPageOffset,
  }
}

export function resolveWorkspaceTrackletViewState(params: {
  loading: boolean
  summaryError?: string | null
  trackletsError?: string | null
  summary: AnalysisSummary | null
  initialized: boolean
  filteredCount: number
}): WorkspaceTrackletViewState {
  if (params.loading) return 'loading'
  if (params.summaryError || params.trackletsError) return 'error'
  if (!params.summary) return 'no_cv_analysis'
  if (!params.initialized) return 'identity_uninitialized'
  if (params.filteredCount === 0) return 'filtered_empty'
  return 'ready'
}

export function filterTrackletsLocally(
  tracklets: Tracklet[],
  opts: {
    searchQuery?: string
    lifecycleFilter?: string
    reviewFilter?: string
  }
): Tracklet[] {
  const q = (opts.searchQuery || '').trim().toLowerCase()
  const lcFilter = opts.lifecycleFilter || 'all'
  const revFilter = opts.reviewFilter || 'all'

  return tracklets.filter((t) => {
    if (lcFilter !== 'all' && t.lifecycle_state !== lcFilter) {
      return false
    }
    if (revFilter !== 'all') {
      const hr = t.human_review_status
      const matchesUnknown =
        (revFilter === 'mark_unknown' || revFilter === 'unresolved') &&
        (hr === 'mark_unknown' || hr === 'unresolved')
      if (!matchesUnknown && hr !== revFilter) {
        return false
      }
    }
    if (q) {
      const hay = [
        String(t.track_id),
        t.tracklet_id || '',
        t.candidate_team || '',
        t.confirmed_team_name || '',
        t.confirmed_player_name || '',
        t.detected_jersey_number || '',
        t.lifecycle_state || '',
        t.human_review_status || '',
      ]
        .join(' ')
        .toLowerCase()
      if (!hay.includes(q)) return false
    }
    return true
  })
}

export type CanonicalMappingViewState =
  | 'MATCH_OR_JOB_NOT_FOUND'
  | 'API_FAILURE'
  | 'TRACKLET_INDEX_UNINITIALIZED'
  | 'EVIDENCE_UNAVAILABLE'
  | 'ROSTER_EMPTY'
  | 'NO_CANONICAL_ASSIGNMENTS'
  | 'READY'

export interface CanonicalApiFailureInfo {
  endpoint: string
  url?: string
  status?: number
  detail: string
}

export function resolveCanonicalMappingViewState(params: {
  mapping: CanonicalPlayerMappingResponse | null
  mappingError?: CanonicalApiFailureInfo | null
  trackletsError?: CanonicalApiFailureInfo | null
  trackletsInitialized?: boolean
  evidenceAvailable?: boolean
  rosterPlayerCount?: number | null
}): CanonicalMappingViewState {
  const {
    mapping,
    mappingError,
    trackletsError,
    trackletsInitialized = false,
    evidenceAvailable = false,
    rosterPlayerCount = null,
  } = params

  // Distinguish missing match/job vs route/server API failures cleanly.
  const isMissingEntityDetail = (detail?: string) => {
    const d = (detail || '').toLowerCase()
    return d.includes('match') && d.includes('not found') || (d.includes('job') && d.includes('not found'))
  }

  if (mapping && (mapping.match_exists === false || mapping.job_exists === false)) {
    return 'MATCH_OR_JOB_NOT_FOUND'
  }
  if (
    (mappingError?.status === 404 && (!trackletsError ? isMissingEntityDetail(mappingError.detail) : trackletsError.status === 404)) ||
    (trackletsError?.status === 404 && isMissingEntityDetail(trackletsError.detail))
  ) {
    return 'MATCH_OR_JOB_NOT_FOUND'
  }
  if (mappingError || trackletsError) {
    return 'API_FAILURE'
  }

  if (!mapping) {
    if (!trackletsInitialized) return 'TRACKLET_INDEX_UNINITIALIZED'
    if (!evidenceAvailable) return 'EVIDENCE_UNAVAILABLE'
    if ((rosterPlayerCount ?? 0) === 0) return 'ROSTER_EMPTY'
    return 'NO_CANONICAL_ASSIGNMENTS'
  }

  const backendState = mapping.canonical_state
  if (
    backendState === 'STAGE_9_MISSING' ||
    backendState === 'TRACKLET_INDEX_UNINITIALIZED' ||
    !mapping.initialized
  ) {
    return 'TRACKLET_INDEX_UNINITIALIZED'
  }
  if (backendState === 'EVIDENCE_UNAVAILABLE' || mapping.evidence_available === false) {
    return 'EVIDENCE_UNAVAILABLE'
  }
  const effectiveRosterCount =
    typeof rosterPlayerCount === 'number'
      ? rosterPlayerCount
      : mapping.summary?.active_roster_players ?? mapping.players?.length ?? 0
  if (backendState === 'ROSTER_EMPTY' || mapping.roster_empty === true || effectiveRosterCount === 0) {
    return 'ROSTER_EMPTY'
  }
  if (
    backendState === 'NO_CANONICAL_ASSIGNMENTS' ||
    (mapping.summary?.verified_mapped_tracklets ?? 0) === 0
  ) {
    return 'NO_CANONICAL_ASSIGNMENTS'
  }
  return 'READY'
}

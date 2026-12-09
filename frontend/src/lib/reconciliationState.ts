// frontend/src/lib/reconciliationState.ts
import type {
  ContextSnapshotRecord,
  EvidenceSampleRecord,
  IdentityMemorySummary,
  ReconciliationCandidate,
  ReconciliationCandidateDetailResponse,
  ReconciliationStatusResponse,
  TrackletEvidenceRecord,
} from '../types'

export const DEFAULT_RECONCILIATION_PAGE_SIZE = 50

export const RECONCILIATION_CANDIDATE_TYPE_OPTIONS: Array<{ value: string; label: string }> = [
  { value: 'all', label: 'All Candidate Types' },
  { value: 'PLAYER_REAPPEARANCE_CANDIDATE', label: 'Player Reappearance' },
  { value: 'TRACKLET_REAPPEARANCE_CANDIDATE', label: 'Recent Tracklet Reappearance' },
]

export const RECONCILIATION_REVIEW_STATUS_OPTIONS: Array<{ value: string; label: string }> = [
  { value: 'all', label: 'All Review States' },
  { value: 'UNREVIEWED', label: 'Unreviewed' },
  { value: 'CANDIDATE_AVAILABLE', label: 'Candidate Proposed' },
  { value: 'CONFIRMED', label: 'Confirmed' },
  { value: 'MANUALLY_ASSIGNED', label: 'Manual Assigned' },
  { value: 'REJECTED', label: 'Rejected' },
  { value: 'UNKNOWN', label: 'Unknown' },
  { value: 'DEFERRED', label: 'Deferred' },
]

export type ReconciliationViewState =
  | 'loading'
  | 'error'
  | 'no_job'
  | 'memory_uninitialized'
  | 'memory_not_ready'
  | 'reconciliation_uninitialized'
  | 'corrupt'
  | 'empty'
  | 'ready'

export interface MemoryHealthUi {
  health: string
  tone: 'neutral' | 'success' | 'warning' | 'danger'
  title: string
  guidance: string
}

export function resolveMemoryHealthUi(summary: IdentityMemorySummary | null): MemoryHealthUi {
  if (!summary) {
    return {
      health: 'UNINITIALIZED',
      tone: 'neutral',
      title: 'Identity Memory Unavailable',
      guidance: 'Load a completed CV job or extract tracklet crops and evidence first.',
    }
  }
  const health = String(summary.memory_health || 'UNINITIALIZED').toUpperCase()
  if (health === 'READY' && summary.initialized) {
    return {
      health,
      tone: 'success',
      title: 'Identity Memory Ready',
      guidance: 'Verified player prototypes, static references, rolling cache, and cannot-link history are current.',
    }
  }
  if (health === 'STALE') {
    return {
      health,
      tone: 'warning',
      title: 'Identity Memory Is Stale',
      guidance:
        'Source roster, references, evidence samples, or reviews changed. Click Refresh Crops & Memory before running a new reconciliation pass.',
    }
  }
  if (health === 'NEEDS_REBUILD') {
    return {
      health,
      tone: 'warning',
      title: 'Memory Projection Needs Rebuild',
      guidance:
        'Authoritative human reviews are preserved. Run Refresh Crops & Memory to rebuild the derived memory gallery.',
    }
  }
  if (health === 'CORRUPT' || health === 'UNVERIFIED_FEATURE_SPACE') {
    return {
      health,
      tone: 'danger',
      title: `Memory Check Failed (${health})`,
      guidance:
        'Feature space provenance or persisted gallery checksum failed validation. Re-extract verified evidence or rebuild memory cleanly from the backend.',
    }
  }
  return {
    health: 'UNINITIALIZED',
    tone: 'neutral',
    title: 'Identity Memory Not Initialized',
    guidance:
      'Prompt 04 identity memory has not been initialized for this match. Extract Tracklet Crops & Evidence first to enable shadow-mode reconciliation.',
  }
}

export function resolveReconciliationViewState(params: {
  loading: boolean
  error?: string | null
  hasJob: boolean
  memorySummary: IdentityMemorySummary | null
  status: ReconciliationStatusResponse | null
  candidateCount: number
}): ReconciliationViewState {
  if (params.loading) return 'loading'
  if (params.error) return 'error'
  if (!params.hasJob) return 'no_job'
  if (params.status?.initialized) {
    if (params.status.run_health === 'CORRUPT') return 'corrupt'
    if (params.candidateCount === 0) return 'empty'
    return 'ready'
  }
  if (!params.memorySummary || !params.memorySummary.initialized) {
    if (params.memorySummary?.memory_health === 'NEEDS_REBUILD' || params.memorySummary?.memory_health === 'CORRUPT') {
      return 'memory_not_ready'
    }
    return 'memory_uninitialized'
  }
  if (params.memorySummary.memory_health !== 'READY') {
    return 'memory_not_ready'
  }
  return 'reconciliation_uninitialized'
}

export function formatCandidateTypeLabel(candidateType: string): string {
  switch (candidateType) {
    case 'PLAYER_REAPPEARANCE_CANDIDATE':
      return 'Player Reappearance Candidate'
    case 'TRACKLET_REAPPEARANCE_CANDIDATE':
      return 'Tracklet Reappearance Candidate (Unverified)'
    case 'HUMAN_CONFIRMED_ASSOCIATION':
      return 'Human Confirmed Association'
    case 'UNRESOLVED_IDENTITY':
      return 'Unresolved Identity'
    case 'REJECTED_ASSOCIATION':
      return 'Rejected Association'
    case 'INELIGIBLE_EVIDENCE':
      return 'Ineligible Evidence'
    default:
      return candidateType
  }
}

export function formatGalleryTypeLabel(galleryType: string): string {
  switch (galleryType) {
    case 'CONFIRMED_TRACKLET':
      return 'Confirmed Player Prototype (Persistent Memory)'
    case 'STATIC_REFERENCE':
      return 'Static Individual Player Reference'
    case 'HYBRID_CONFIRMED_AND_STATIC':
      return 'Hybrid Confirmed Prototype + Static Reference'
    case 'RECENT_ROLLING_MEMORY':
      return 'Earlier Tracklet (Rolling Cache)'
    default:
      return galleryType
  }
}

export interface CandidateReviewCapabilities {
  canConfirm: boolean
  confirmDisabledReason: string | null
  canApproveResolvedCanonical: boolean
  resolvedCanonicalPlayerId: string | null
  resolvedCanonicalPlayerName: string | null
  resolvedCanonicalDisabledReason: string | null
  canReject: boolean
  canManualAssign: boolean
  canReassign: boolean
  canMarkUnknown: boolean
  canDefer: boolean
}

export function getSupportedActionsForCandidate(
  candidate: ReconciliationCandidate | null,
  isTrackAlreadyAssigned: boolean
): CandidateReviewCapabilities {
  if (!candidate) {
    return {
      canConfirm: false,
      confirmDisabledReason: 'Select a candidate to review.',
      canApproveResolvedCanonical: false,
      resolvedCanonicalPlayerId: null,
      resolvedCanonicalPlayerName: null,
      resolvedCanonicalDisabledReason: 'Select a candidate to review.',
      canReject: false,
      canManualAssign: false,
      canReassign: false,
      canMarkUnknown: false,
      canDefer: false,
    }
  }
  const isPlayerCandidate =
    candidate.candidate_type === 'PLAYER_REAPPEARANCE_CANDIDATE' && Boolean(candidate.target_player_id)
  const cr = candidate.canonical_resolution || null
  let confirmDisabledReason: string | null = null
  if (!isPlayerCandidate) {
    confirmDisabledReason =
      'Recent tracklet-to-tracklet suggestions have no verified roster player ID and cannot be directly confirmed as a canonical player identity. Resolve via a verified anchor tracklet (Approve Canonical Assignment), Assign Roster Player, or Reject.'
  } else if (isTrackAlreadyAssigned) {
    confirmDisabledReason =
      'This tracklet already has a confirmed/manually assigned player. Use Reassign Identity to change its assignment.'
  } else if (candidate.cannot_link_blocked) {
    confirmDisabledReason = 'Blocked by existing cannot-link rejection history.'
  }

  let canApproveResolvedCanonical = false
  let resolvedCanonicalDisabledReason: string | null = null
  if (candidate.candidate_type === 'TRACKLET_REAPPEARANCE_CANDIDATE') {
    if (isTrackAlreadyAssigned) {
      resolvedCanonicalDisabledReason = 'Query tracklet already holds a verified canonical identity.'
    } else if (!cr || !cr.eligible_for_canonical_assignment) {
      resolvedCanonicalDisabledReason = describeResolutionBlockReason(cr?.resolution_status || 'UNVERIFIED_SOURCE_TRACKLET')
    } else {
      canApproveResolvedCanonical = true
    }
  }

  return {
    canConfirm: isPlayerCandidate && !isTrackAlreadyAssigned && !candidate.cannot_link_blocked,
    confirmDisabledReason,
    canApproveResolvedCanonical,
    resolvedCanonicalPlayerId: cr?.resolved_player_id ?? null,
    resolvedCanonicalPlayerName: cr?.resolved_player_name ?? null,
    resolvedCanonicalDisabledReason,
    canReject: true,
    canManualAssign: !isTrackAlreadyAssigned && !candidate.cannot_link_blocked,
    canReassign: isTrackAlreadyAssigned,
    canMarkUnknown: true,
    canDefer: true,
  }
}

export function describeResolutionBlockReason(status: string): string {
  switch (status) {
    case 'UNVERIFIED_SOURCE_TRACKLET':
      return 'Blocked: earlier candidate tracklet has no human-verified canonical player mapping yet (unverified A→B chains are not propagated).'
    case 'STALE_OR_REVOKED_SOURCE':
      return 'Blocked: earlier candidate tracklet association was revoked or superseded.'
    case 'CANNOT_LINK_BLOCKED':
      return 'Blocked: human rejection / cannot-link history prevents assigning this player.'
    case 'TEMPORAL_OVERLAP_CONFLICT':
      return 'Blocked: query tracklet overlaps in frames/time with an already verified tracklet for this player.'
    case 'INELIGIBLE_EVIDENCE':
      return 'Blocked: query tracklet appearance evidence is marked ineligible.'
    case 'EXISTING_CONFIRMED_IDENTITY_CONFLICT':
      return 'Blocked: query tracklet already holds a verified canonical identity.'
    case 'TEAM_CONSTRAINT_MISMATCH':
      return 'Blocked: resolved player belongs to an incompatible team constraint.'
    case 'INACTIVE_ROSTER_PLAYER':
      return 'Blocked: target roster player is missing or archived.'
    case 'CAUSAL_FUTURE_ANCHOR_BLOCKED':
      return 'Blocked in CAUSAL mode: candidate tracklet does not strictly precede the query tracklet.'
    default:
      return `Canonical assignment blocked (${status}).`
  }
}

export interface ComparisonEvidenceCard {
  key: string
  label: string
  collection: 'QUERY_SAMPLE' | 'CONFIRMED_TRACKLET' | 'STATIC_REFERENCE' | 'RECENT_TRACKLET' | string
  imageUrl: string | null
  frameId?: number | null
  timestampSeconds?: number | null
  timestampSource?: string | null
  similarity?: number | null
  comparisonMode?: string | null
  visibilityMaskStatus?: string | null
  sharpness?: number | null
  bboxHeight?: number | null
  cropDigest?: string | null
  selectionReason?: string | null
  subtitle?: string | null
}

export function buildEvidenceComparisonView(params: {
  detail: ReconciliationCandidateDetailResponse
  queryTrackEvidence?: TrackletEvidenceRecord | null
  targetTrackEvidence?: TrackletEvidenceRecord | null
}): {
  queryItems: ComparisonEvidenceCard[]
  candidateItems: ComparisonEvidenceCard[]
} {
  const { detail, queryTrackEvidence, targetTrackEvidence } = params
  const cand = detail.candidate
  const querySamplesById = new Map<string, EvidenceSampleRecord>()
  for (const s of queryTrackEvidence?.samples || []) {
    querySamplesById.set(s.sample_id, s)
  }

  const queryItems: ComparisonEvidenceCard[] = (cand.evidence_sample_refs || []).map((ref) => {
    const full = querySamplesById.get(ref.sample_id)
    return {
      key: ref.sample_id,
      label: full ? `${full.slot.toUpperCase()} Crop` : ref.sample_id,
      collection: 'QUERY_SAMPLE',
      imageUrl: full?.url ?? null,
      frameId: ref.frame_id,
      timestampSeconds: full?.timestamp_seconds ?? ref.timestamp_seconds ?? null,
      timestampSource: full?.timestamp_source ?? null,
      visibilityMaskStatus: full?.visibility_mask_status ?? cand.visibility_mask_status,
      sharpness: full?.sharpness_measure ?? null,
      bboxHeight: full?.bbox_height ?? null,
      cropDigest: ref.crop_sha256,
      selectionReason: full?.selection_reason ?? null,
      subtitle: `${cand.source_tracklet_id} • Frame #${ref.frame_id}`,
    }
  })

  // If evidence_sample_refs empty but queryTrackEvidence had samples, include them transparently
  if (queryItems.length === 0 && queryTrackEvidence?.samples?.length) {
    for (const s of queryTrackEvidence.samples) {
      queryItems.push({
        key: s.sample_id,
        label: `${s.slot.toUpperCase()} Crop`,
        collection: 'QUERY_SAMPLE',
        imageUrl: s.url ?? null,
        frameId: s.frame_id,
        timestampSeconds: s.timestamp_seconds ?? null,
        timestampSource: s.timestamp_source ?? null,
        visibilityMaskStatus: s.visibility_mask_status,
        sharpness: s.sharpness_measure,
        bboxHeight: s.bbox_height,
        cropDigest: s.crop_sha256,
        selectionReason: s.selection_reason,
        subtitle: `${cand.source_tracklet_id} • Frame #${s.frame_id}`,
      })
    }
  }

  const targetSamplesById = new Map<string, EvidenceSampleRecord>()
  const targetSamplesByFrame = new Map<number, EvidenceSampleRecord>()
  for (const s of targetTrackEvidence?.samples || []) {
    targetSamplesById.set(s.sample_id, s)
    targetSamplesByFrame.set(s.frame_id, s)
  }

  const candidateItems: ComparisonEvidenceCard[] = (cand.prototype_comparisons || []).map((proto, idx) => {
    const isStatic = proto.collection === 'STATIC_REFERENCE'
    const matchedSample =
      (!isStatic ? targetSamplesById.get(proto.prototype_ref_id) : undefined) ||
      (proto.frame_id != null ? targetSamplesByFrame.get(proto.frame_id) : undefined)
    const imageUrl = isStatic
      ? `/api/reference-images/${encodeURIComponent(proto.prototype_ref_id)}/file`
      : (matchedSample?.url ?? null)

    return {
      key: `${proto.collection}_${proto.prototype_ref_id}_${idx}`,
      label: isStatic
        ? 'Static Player Reference'
        : proto.collection === 'CONFIRMED_TRACKLET'
        ? 'Confirmed Tracklet Prototype'
        : 'Recent Tracklet Sample',
      collection: proto.collection,
      imageUrl,
      frameId: proto.frame_id ?? matchedSample?.frame_id ?? null,
      timestampSeconds: matchedSample?.timestamp_seconds ?? null,
      timestampSource: matchedSample?.timestamp_source ?? null,
      similarity: proto.similarity,
      comparisonMode: proto.comparison_mode,
      visibilityMaskStatus: proto.visibility_mask_status ?? matchedSample?.visibility_mask_status ?? null,
      sharpness: matchedSample?.sharpness_measure ?? null,
      bboxHeight: matchedSample?.bbox_height ?? null,
      cropDigest: matchedSample?.crop_sha256 ?? null,
      selectionReason: proto.prototype_selection || proto.suitability || matchedSample?.selection_reason || null,
      subtitle: isStatic
        ? `Asset ${proto.prototype_ref_id}`
        : `${proto.source_tracklet_id || cand.target_tracklet_id || 'tracklet'} • Frame #${proto.frame_id ?? '?'}`,
    }
  })

  return { queryItems, candidateItems }
}

export function findClosestContextSnapshot(
  snapshots: ContextSnapshotRecord[],
  targetTimestampSeconds: number | null | undefined
): ContextSnapshotRecord | null {
  const usable = (snapshots || []).filter((s) => s.capture_status === 'CAPTURED' && Boolean(s.url))
  if (usable.length === 0) return null
  if (targetTimestampSeconds == null || !Number.isFinite(targetTimestampSeconds)) {
    return usable[0]
  }
  let best = usable[0]
  let bestDelta = Math.abs(best.timestamp_seconds - targetTimestampSeconds)
  for (let i = 1; i < usable.length; i += 1) {
    const delta = Math.abs(usable[i].timestamp_seconds - targetTimestampSeconds)
    if (delta < bestDelta) {
      best = usable[i]
      bestDelta = delta
    }
  }
  return best
}

export function describeConflictCode(code: string): string {
  switch (code) {
    case 'CANNOT_LINK_REJECTED':
      return 'Previously rejected by a human operator (cannot-link memory rule active).'
    case 'CONFIRMED_PLAYER_TEMPORAL_OVERLAP':
      return 'Query tracklet overlaps in video time with an already confirmed tracklet for this player.'
    case 'TEMPORAL_OVERLAP_CONFLICT':
      return 'Tracklets share simultaneous frames or timestamps and cannot form a sequential reappearance.'
    case 'NON_POSITIVE_TEMPORAL_GAP':
    case 'ZERO_FRAME_OR_TIMESTAMP_GAP':
      return 'Tracklet timestamps or frames have zero positive separation.'
    case 'NEGATIVE_TEMPORAL_GAP':
      return 'Candidate tracklet ends after the query tracklet begins (non-chronological order).'
    case 'EXISTING_CONFIRMED_IDENTITY_CONFLICT':
      return 'Tracklet already holds a conflicting human-confirmed player assignment.'
    case 'CAUSAL_FUTURE_PROTOTYPE_WITHHELD':
      return 'Withheld in CAUSAL mode because the prototype sample occurs after the query tracklet start.'
    case 'ALL_ZERO_UNAVAILABLE':
      return 'Swin6 part_visibility masks are [0,0,0,0,0,0]; comparison relies on unmasked cosine fallback.'
    default:
      return code
  }
}

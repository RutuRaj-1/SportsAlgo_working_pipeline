// Pure helper utilities for Prompt 07 Blind Ground-Truth Annotation & Re-ID Evaluation

import type { ReIDMetricSummary } from '../types'

export const GT_CONDITION_TAGS: Array<{ value: string; label: string }> = [
  { value: 'DAYLIGHT', label: 'Daylight' },
  { value: 'NIGHT', label: 'Night' },
  { value: 'POOR_LIGHTING', label: 'Poor Lighting' },
  { value: 'HEAVY_OCCLUSION', label: 'Heavy Occlusion' },
  { value: 'PARTIAL_BODY_VISIBLE', label: 'Partial Body Visible' },
  { value: 'DISTANT_PLAYER', label: 'Distant Player' },
  { value: 'LOW_RESOLUTION', label: 'Low Resolution' },
  { value: 'SIMILAR_KIT_APPEARANCE', label: 'Similar Kit Appearance' },
  { value: 'DIFFERENT_VIEWPOINT', label: 'Different Viewpoint' },
  { value: 'MOTION_BLUR', label: 'Motion Blur' },
  { value: 'OTHER', label: 'Other' },
]

export const GT_LABEL_STATUS_OPTIONS: Array<{ value: string; label: string }> = [
  { value: 'all', label: 'All Annotation States' },
  { value: 'UNANNOTATED', label: 'Unannotated' },
  { value: 'IDENTIFIED', label: 'Identified (GT Player)' },
  { value: 'UNKNOWN', label: 'Unknown' },
  { value: 'AMBIGUOUS', label: 'Ambiguous' },
  { value: 'INSUFFICIENT_VISUAL_EVIDENCE', label: 'Insufficient Visual Evidence' },
  { value: 'CONTAMINATED_TRACKLET', label: 'Contaminated Tracklet' },
  { value: 'NOT_EVALUABLE', label: 'Not Evaluable' },
]

export const GAP_BUCKET_DISPLAY: Array<{ id: string; label: string; primary?: boolean }> = [
  { id: '0_to_2_seconds', label: '0–2s' },
  { id: '2_to_5_seconds', label: '2–5s' },
  { id: '5_to_10_seconds', label: '5–10s' },
  { id: '10_to_15_seconds', label: '10–15s' },
  { id: '15_to_20_seconds', label: '15–20s (Primary Target)', primary: true },
  { id: '20_to_30_seconds', label: '20–30s' },
  { id: 'above_30_seconds', label: '>30s' },
]

export function formatEvalRate(value: number | null | undefined, status?: string): string {
  if (status === 'INSUFFICIENT_EVALUATION_DATA' || value === null || value === undefined || !Number.isFinite(value)) {
    return 'INSUFFICIENT_DATA'
  }
  return `${(value * 100).toFixed(1)}%`
}

export function formatMrr(value: number | null | undefined, status?: string): string {
  if (status === 'INSUFFICIENT_EVALUATION_DATA' || value === null || value === undefined || !Number.isFinite(value)) {
    return 'INSUFFICIENT_DATA'
  }
  return value.toFixed(4)
}

export function candidateScopeTitle(scope: string): string {
  switch (scope) {
    case 'OVERALL_RECONCILIATION':
      return 'Overall Reconciliation (All Eligible Targets)'
    case 'TRACKLET_REAPPEARANCE_CANDIDATE':
      return 'Tracklet-to-Tracklet Reappearance'
    case 'PLAYER_REAPPEARANCE_CANDIDATE':
      return 'Player-Gallery Reappearance (All)'
    case 'STATIC_REFERENCE':
      return 'Player Static Reference Gallery'
    case 'CONFIRMED_TRACKLET':
      return 'Confirmed Player Tracklet Prototypes'
    case 'HYBRID_CONFIRMED_AND_STATIC':
      return 'Hybrid Confirmed + Static References'
    default:
      return scope
  }
}

export function hasBlindLeakFields(obj: Record<string, any> | null | undefined): boolean {
  if (!obj || typeof obj !== 'object') return false
  const forbiddenKeys = [
    'candidate_rank',
    'appearance_similarity',
    'best_exemplar_similarity',
    'medoid_similarity',
    'candidate_id',
    'reconciliation_run_id',
    'target_player_id',
    'target_tracklet_id',
  ]
  return forbiddenKeys.some((k) => k in obj && obj[k] !== undefined && obj[k] !== null)
}

export function isPrimaryGapTarget(bucketId: string): boolean {
  return bucketId === '15_to_20_seconds'
}

export function metricRowHasData(summary: ReIDMetricSummary | null | undefined): boolean {
  return Boolean(summary && summary.metric_status === 'EVALUATED' && summary.evaluable_query_count > 0)
}

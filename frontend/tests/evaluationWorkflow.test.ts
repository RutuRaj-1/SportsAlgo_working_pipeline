import assert from 'node:assert/strict'
import test from 'node:test'

import {
  candidateScopeTitle,
  formatEvalRate,
  formatMrr,
  GAP_BUCKET_DISPLAY,
  GT_CONDITION_TAGS,
  GT_LABEL_STATUS_OPTIONS,
  hasBlindLeakFields,
  isPrimaryGapTarget,
  metricRowHasData,
} from '../src/lib/evaluationState.ts'
import {
  annotateGroundTruthTracklet,
  createGroundTruthDataset,
  fetchGroundTruthTracklets,
  fetchReIDEvaluation,
  fetchReIDEvaluationQueries,
  freezeGroundTruthDataset,
  getReIDEvaluationExportUrl,
  runReIDEvaluation,
} from '../src/services/api.ts'
import type { ReIDMetricSummary } from '../src/types/index.ts'

test('gap buckets cover exact 7 intervals with 15-20s primary target highlighted', () => {
  assert.equal(GAP_BUCKET_DISPLAY.length, 7)
  assert.deepEqual(
    GAP_BUCKET_DISPLAY.map((g) => g.id),
    [
      '0_to_2_seconds',
      '2_to_5_seconds',
      '5_to_10_seconds',
      '10_to_15_seconds',
      '15_to_20_seconds',
      '20_to_30_seconds',
      'above_30_seconds',
    ]
  )
  assert.equal(isPrimaryGapTarget('15_to_20_seconds'), true)
  assert.equal(isPrimaryGapTarget('10_to_15_seconds'), false)
  assert.ok(GT_CONDITION_TAGS.some((t) => t.value === 'NIGHT'))
  assert.ok(GT_LABEL_STATUS_OPTIONS.some((s) => s.value === 'CONTAMINATED_TRACKLET'))
})

test('metric formatting distinguishes INSUFFICIENT_EVALUATION_DATA from valid zero rates', () => {
  assert.equal(formatEvalRate(null, 'INSUFFICIENT_EVALUATION_DATA'), 'INSUFFICIENT_DATA')
  assert.equal(formatMrr(null, 'INSUFFICIENT_EVALUATION_DATA'), 'INSUFFICIENT_DATA')
  assert.equal(formatEvalRate(0.0, 'EVALUATED'), '0.0%')
  assert.equal(formatEvalRate(0.75, 'EVALUATED'), '75.0%')
  assert.equal(formatMrr(0.8333, 'EVALUATED'), '0.8333')

  const emptySummary: ReIDMetricSummary = {
    metric_status: 'INSUFFICIENT_EVALUATION_DATA',
    evaluable_query_count: 0,
    queries_with_any_candidate: 0,
    queries_with_correct_top_1: 0,
    queries_with_correct_top_5: 0,
    queries_with_correct_any: 0,
    queries_with_wrong_top_1: 0,
    known_gt_candidates_total: 0,
    wrong_identity_candidates_total: 0,
    unresolved_target_candidates_total: 0,
    recall_at_1: null,
    recall_at_5: null,
    precision_at_1: null,
    precision_at_5: null,
    top_1_accuracy: null,
    mrr: null,
    candidate_coverage: null,
    wrong_identity_candidate_rate: null,
    mean_gap_seconds: null,
    median_gap_seconds: null,
  }
  assert.equal(metricRowHasData(emptySummary), false)
  assert.equal(candidateScopeTitle('TRACKLET_REAPPEARANCE_CANDIDATE'), 'Tracklet-to-Tracklet Reappearance')
  assert.equal(candidateScopeTitle('STATIC_REFERENCE'), 'Player Static Reference Gallery')
})

test('blind leak guard catches forbidden prediction fields', () => {
  assert.equal(
    hasBlindLeakFields({ tracklet_id: 'trk_0001', annotation_status: 'UNANNOTATED', duration_seconds: 3.2 }),
    false
  )
  assert.equal(hasBlindLeakFields({ tracklet_id: 'trk_0001', appearance_similarity: 0.89 }), true)
  assert.equal(hasBlindLeakFields({ tracklet_id: 'trk_0001', candidate_rank: 1 }), true)
})

test('Prompt 07 ground-truth & evaluation API client hits exact routes and query strings', async () => {
  const originalFetch = globalThis.fetch
  const calls: Array<{ url: string; method: string }> = []

  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = typeof input === 'string' ? input : input.toString()
    calls.push({ url, method: init?.method || 'GET' })
    return new Response(
      JSON.stringify({
        ok: true,
        dataset_id: 'gt_abc123',
        evaluation_run_id: 'eval_xyz999',
        tracklets: [],
        queries: [],
        total: 0,
      }),
      { status: 200, headers: { 'Content-Type': 'application/json' } }
    )
  }) as typeof fetch

  try {
    await createGroundTruthDataset('m1', 'j1', { annotator_id: 'A1', dataset_split: 'PILOT' })
    await fetchGroundTruthTracklets('m1', 'gt_abc123', {
      annotation_status: 'IDENTIFIED',
      limit: 50,
      offset: 100,
    })
    await annotateGroundTruthTracklet('m1', 'gt_abc123', 'trk_0001', {
      annotator_id: 'A1',
      label_status: 'IDENTIFIED',
      gt_identity_key: 'GT_PLAYER_001',
    })
    await freezeGroundTruthDataset('m1', 'gt_abc123', { annotator_id: 'A1' })
    await runReIDEvaluation('m1', { dataset_id: 'gt_abc123', reconciliation_run_id: 'recon_1' })
    await fetchReIDEvaluation('m1', 'eval_xyz999')
    await fetchReIDEvaluationQueries('m1', 'eval_xyz999', {
      gap_bucket: '15_to_20_seconds',
      verdict: 'CORRECT',
      limit: 25,
      offset: 0,
    })

    assert.equal(calls[0].url, '/api/matches/m1/jobs/j1/ground-truth/datasets')
    assert.equal(calls[0].method, 'POST')
    assert.equal(
      calls[1].url,
      '/api/matches/m1/ground-truth/datasets/gt_abc123/tracklets?annotation_status=IDENTIFIED&limit=50&offset=100'
    )
    assert.equal(calls[2].url, '/api/matches/m1/ground-truth/datasets/gt_abc123/tracklets/trk_0001/annotate')
    assert.equal(calls[3].url, '/api/matches/m1/ground-truth/datasets/gt_abc123/freeze')
    assert.equal(calls[4].url, '/api/matches/m1/evaluation/runs')
    assert.equal(calls[5].url, '/api/matches/m1/evaluation/runs/eval_xyz999')
    assert.equal(
      calls[6].url,
      '/api/matches/m1/evaluation/runs/eval_xyz999/queries?gap_bucket=15_to_20_seconds&verdict=CORRECT&limit=25&offset=0'
    )
    assert.equal(
      getReIDEvaluationExportUrl('m1', 'eval_xyz999', 'csv'),
      '/api/matches/m1/evaluation/runs/eval_xyz999/export?format=csv'
    )
  } finally {
    globalThis.fetch = originalFetch
  }
})

import assert from 'node:assert/strict'
import test from 'node:test'

import {
  ApiError,
  batchNeedsResume,
  fetchMatchOverview,
  previewGroupReviewPlan,
  sourceVideoUrl,
  submitGroupReviewBatch,
  videoDownloadUrl,
} from '../src/services/api.ts'

type Reply = { status: number; body: any }

function mockFetch(replies: Reply[]) {
  const calls: Array<{ url: string; method: string; body?: any }> = []
  const original = globalThis.fetch
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    calls.push({ url: String(input), method: init?.method || 'GET', body: init?.body ? JSON.parse(String(init.body)) : undefined })
    const next = replies.shift()
    if (!next) throw new Error('unexpected extra request')
    return new Response(JSON.stringify(next.body), { status: next.status, headers: { 'Content-Type': 'application/json' } })
  }) as typeof fetch
  return { calls, restore: () => (globalThis.fetch = original) }
}

const commit = {
  job_id: 'job_1',
  proposal_run_id: 'gpr_1',
  proposal_group_id: 'pg_1',
  reviewer: 'Analyst',
  idempotency_key: 'grb-key-0001',
  expected_canonical_revision: 'r'.repeat(64),
  expected_proposal_content_sha256: 's'.repeat(64),
}

test('group review batches resolve committed, replayed and 409 batch outcomes and keep the HTTP status', async () => {
  const { calls, restore } = mockFetch([
    { status: 201, body: { ok: true, batch_id: 'grb_1', batch_status: 'COMMITTED', committed_event_ids: ['ide_1', 'ide_2'] } },
    { status: 200, body: { ok: true, batch_id: 'grb_1', batch_status: 'ALREADY_COMMITTED', committed_event_ids: ['ide_1', 'ide_2'] } },
    { status: 409, body: { ok: false, batch_id: 'grb_2', batch_status: 'PARTIALLY_COMMITTED', committed_event_ids: ['ide_3'] } },
    { status: 409, body: { ok: false, batch_status: 'STALE_REVIEW_PLAN', code: 'STALE_CANONICAL_REVISION', committed_event_ids: [] } },
  ])
  try {
    const first = await submitGroupReviewBatch('match_1', commit)
    assert.equal(first.http_status, 201)
    assert.equal(first.batch_status, 'COMMITTED')
    assert.equal(calls[0].url, '/api/matches/match_1/identity/review/batches')
    assert.equal(calls[0].body.idempotency_key, 'grb-key-0001')
    const replay = await submitGroupReviewBatch('match_1', commit)
    assert.equal(replay.batch_status, 'ALREADY_COMMITTED')
    const partial = await submitGroupReviewBatch('match_1', commit)
    assert.equal(partial.http_status, 409)
    assert.equal(batchNeedsResume(partial), true)
    const stale = await submitGroupReviewBatch('match_1', commit)
    assert.equal(stale.code, 'STALE_CANONICAL_REVISION')
    assert.equal(batchNeedsResume(stale), false)
  } finally {
    restore()
  }
})

test('validation errors without a batch body reject with a coded ApiError', async () => {
  const { restore } = mockFetch([
    { status: 409, body: { detail: { code: 'IDEMPOTENCY_KEY_REUSED', message: 'key reused' } } },
  ])
  try {
    await assert.rejects(submitGroupReviewBatch('match_1', commit), (error: unknown) => {
      assert.ok(error instanceof ApiError)
      assert.equal(error.code, 'IDEMPOTENCY_KEY_REUSED')
      return true
    })
  } finally {
    restore()
  }
})

test('plan preview posts the selection and overview builds query strings', async () => {
  const { calls, restore } = mockFetch([
    { status: 200, body: { plan_id: 'rpl_1', plan_status: 'DISCONNECTED_SELECTION', committable: false, components: [['trk_1'], ['trk_3']] } },
    { status: 200, body: { match_id: 'match_1' } },
  ])
  try {
    const plan = await previewGroupReviewPlan('match_1', { job_id: 'job_1', proposal_run_id: 'gpr_1', proposal_group_id: 'pg_1', excluded_tracklet_ids: ['trk_2'] })
    assert.equal(plan.committable, false)
    assert.deepEqual(calls[0].body.excluded_tracklet_ids, ['trk_2'])
    await fetchMatchOverview('match_1', { jobId: 'job_1', includeVideoFreshness: false })
    assert.equal(calls[1].url, '/api/matches/match_1/overview?job_id=job_1&include_video_freshness=false')
  } finally {
    restore()
  }
})

test('video URLs are built from registered server paths only', () => {
  assert.equal(sourceVideoUrl('match_1'), '/api/matches/match_1/source-video')
  assert.equal(videoDownloadUrl('/api/matches/m/jobs/j/videos/rv_1/download'), '/api/matches/m/jobs/j/videos/rv_1/download')
})

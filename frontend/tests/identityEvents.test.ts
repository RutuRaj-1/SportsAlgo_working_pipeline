import assert from 'node:assert/strict'
import test from 'node:test'

import {
  ApiError,
  fetchCanonicalIdentities,
  fetchTrackletCanonicalIdentity,
  isIdentityConflict,
  isStaleCanonicalRevision,
  newIdempotencyKey,
  submitIdentityEvent,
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

const committed = {
  ok: true,
  commit_status: 'COMMITTED',
  idempotent_replay: false,
  event_id: 'ide_1',
  event_type: 'link_tracklets',
  job_id: 'job_1',
  affected_canonical_identity_ids: ['cid_1'],
  canonical_revision: 'r1',
  memory_revision: null,
  projection_status: 'CONSISTENT',
  projection_recovery_required: false,
  projection_errors: [],
  new_conflicts: [],
  resulting_state: {},
}

const payload = {
  event_type: 'link_tracklets' as const,
  job_id: 'job_1',
  idempotency_key: 'link-ab-0001',
  reviewer: 'QA',
  subject: { source_track_id: 1 },
  object: { source_track_id: 2 },
}

test('identity event submission classifies committed, replayed and recovery-required outcomes', async () => {
  const { calls, restore } = mockFetch([
    { status: 201, body: committed },
    { status: 200, body: { ...committed, commit_status: 'ALREADY_COMMITTED', idempotent_replay: true } },
    { status: 201, body: { ...committed, projection_status: 'RECOVERY_REQUIRED', projection_recovery_required: true } },
  ])
  try {
    assert.equal((await submitIdentityEvent('m1', payload)).outcome, 'COMMITTED')
    assert.equal((await submitIdentityEvent('m1', payload)).outcome, 'IDEMPOTENT_REPLAY')
    const pending = await submitIdentityEvent('m1', payload)
    assert.equal(pending.outcome, 'COMMITTED_PROJECTION_RECOVERY_REQUIRED')
    assert.equal(pending.commit_status, 'COMMITTED')
    assert.equal(calls[0].method, 'POST')
    assert.ok(calls[0].url.endsWith('/matches/m1/identity/events'))
    assert.deepEqual(calls[0].body, payload)
    assert.equal(calls[1].body.idempotency_key, calls[0].body.idempotency_key)
  } finally {
    restore()
  }
})

test('structured conflict and stale-revision errors keep their code and body', async () => {
  const { restore } = mockFetch([
    { status: 409, body: { detail: { code: 'IDENTITY_CONFLICT', message: 'would be AMBIGUOUS', committed: false, new_conflicts: [{ type: 'CANNOT_LINK_VIOLATION' }] } } },
    { status: 409, body: { detail: { code: 'STALE_CANONICAL_REVISION', message: 'reload', committed: false, current_canonical_revision: 'r2' } } },
    { status: 409, body: { detail: 'plain legacy conflict' } },
  ])
  try {
    await assert.rejects(submitIdentityEvent('m1', payload), (err: unknown) => {
      assert.ok(err instanceof ApiError)
      assert.ok(isIdentityConflict(err))
      assert.equal(err.message, 'would be AMBIGUOUS')
      assert.equal(err.body.new_conflicts[0].type, 'CANNOT_LINK_VIOLATION')
      assert.equal(err.body.committed, false)
      return true
    })
    await assert.rejects(submitIdentityEvent('m1', payload), (err: unknown) => {
      assert.ok(isStaleCanonicalRevision(err))
      assert.equal((err as ApiError).body.current_canonical_revision, 'r2')
      return true
    })
    await assert.rejects(submitIdentityEvent('m1', payload), (err: unknown) => {
      assert.equal((err as ApiError).code, undefined)
      assert.equal((err as ApiError).detail, 'plain legacy conflict')
      return true
    })
  } finally {
    restore()
  }
})

test('canonical read clients build paginated, filtered and tracklet URLs', async () => {
  const listing = { match_id: 'm1', projection: {}, state_filter: ['PROVISIONAL'], total: 0, limit: 10, offset: 20, identities: [], unresolved_tracklets: 3 }
  const { calls, restore } = mockFetch([
    { status: 200, body: listing },
    { status: 200, body: { state: 'UNKNOWN', display_label: '#15 unresolved' } },
  ])
  try {
    const res = await fetchCanonicalIdentities('m1', { state: ['PROVISIONAL', 'AMBIGUOUS'], limit: 10, offset: 20 })
    assert.equal(res.unresolved_tracklets, 3)
    assert.ok(calls[0].url.endsWith('/matches/m1/canonical-identities?state=PROVISIONAL%2CAMBIGUOUS&limit=10&offset=20'))
    const one = await fetchTrackletCanonicalIdentity('m1', 'job_1', 'trk_0015')
    assert.equal(one.state, 'UNKNOWN')
    assert.ok(calls[1].url.endsWith('/matches/m1/jobs/job_1/tracklets/trk_0015/canonical'))
    assert.ok(calls.every((c) => c.method === 'GET'))
  } finally {
    restore()
  }
})

test('idempotency keys are unique and long enough for the server contract', () => {
  const a = newIdempotencyKey('link')
  const b = newIdempotencyKey('link')
  assert.notEqual(a, b)
  assert.ok(a.startsWith('link-') && a.length >= 8)
})

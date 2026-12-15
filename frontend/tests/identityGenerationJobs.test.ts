import assert from 'node:assert/strict'
import test from 'node:test'

import { generateMatchIdentity, waitForIdentityGenerationJob } from '../src/services/api.ts'

type Reply = { status: number; body: any }

function mockFetch(replies: Reply[]) {
  const calls: Array<{ url: string; method: string }> = []
  const original = globalThis.fetch
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    calls.push({ url: String(input), method: init?.method || 'GET' })
    const next = replies.shift()
    if (!next) throw new Error('unexpected extra request')
    return new Response(JSON.stringify(next.body), {
      status: next.status,
      headers: { 'Content-Type': 'application/json' },
    })
  }) as typeof fetch
  return { calls, restore: () => (globalThis.fetch = original) }
}

const accepted = {
  identity_generation_job_id: 'igj_abc',
  match_id: 'm1',
  status: 'queued',
  terminal: false,
  outcome: 'CREATED',
}

test('HTTP 202 is not treated as completion: the client polls until the job completes', async () => {
  const result = { manifest: { counts: { tracklets: 3, crops_extracted: 7 } }, tracklets_index: { tracklet_count: 3 } }
  const { calls, restore } = mockFetch([
    { status: 202, body: accepted },
    { status: 200, body: { ...accepted, status: 'running', progress_pct: 40 } },
    { status: 200, body: { ...accepted, status: 'running', progress_pct: 80 } },
    { status: 200, body: { ...accepted, status: 'completed', terminal: true, progress_pct: 100, result } },
  ])
  const seen: number[] = []
  try {
    const res = await generateMatchIdentity('m1', { job_id: 'job_1' }, {
      pollIntervalMs: 1,
      onProgress: (s) => seen.push(s.progress_pct ?? -1),
    })
    assert.equal(res.manifest.counts.crops_extracted, 7)
    assert.equal(res.tracklets_index.tracklet_count, 3)
    assert.deepEqual(seen, [40, 80, 100])
    assert.equal(calls[0].method, 'POST')
    assert.ok(calls[0].url.endsWith('/matches/m1/identity/generate'))
    assert.ok(calls.slice(1).every((c) => c.method === 'GET' && c.url.endsWith('/matches/m1/identity/jobs/igj_abc')))
  } finally {
    restore()
  }
})

test('a failed background job rejects with its persisted error instead of reporting success', async () => {
  const { restore } = mockFetch([
    { status: 202, body: accepted },
    { status: 200, body: { ...accepted, status: 'failed', terminal: true, error_message: 'SOURCE_CHANGED: resubmit' } },
  ])
  try {
    await assert.rejects(generateMatchIdentity('m1', {}, { pollIntervalMs: 1 }), /SOURCE_CHANGED/)
  } finally {
    restore()
  }
})

test('completed reuse (HTTP 200 with a completed job) resolves with the stored result; legacy bodies pass through', async () => {
  const result = { manifest: { counts: { tracklets: 1 } }, tracklets_index: { tracklet_count: 1 } }
  const done = { ...accepted, status: 'completed', terminal: true, outcome: 'REUSED_COMPLETED', result }
  let mock = mockFetch([{ status: 200, body: done }, { status: 200, body: done }])
  try {
    const res = await generateMatchIdentity('m1', {}, { pollIntervalMs: 1 })
    assert.equal(res.tracklets_index.tracklet_count, 1)
  } finally {
    mock.restore()
  }
  mock = mockFetch([{ status: 200, body: { manifest: { counts: { tracklets: 2 } }, tracklets_index: { tracklet_count: 2 } } }])
  try {
    const res = await generateMatchIdentity('m1', {})
    assert.equal(res.tracklets_index.tracklet_count, 2)
    assert.equal(mock.calls.length, 1)
  } finally {
    mock.restore()
  }
})

test('waiting is bounded by a timeout', async () => {
  const { restore } = mockFetch(Array.from({ length: 50 }, () => ({ status: 200, body: { ...accepted, status: 'running' } })))
  try {
    await assert.rejects(waitForIdentityGenerationJob('m1', 'igj_abc', { pollIntervalMs: 1, timeoutMs: 5 }), /Timed out/)
  } finally {
    restore()
  }
})

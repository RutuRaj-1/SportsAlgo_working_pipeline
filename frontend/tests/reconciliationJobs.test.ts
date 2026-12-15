import assert from 'node:assert/strict'
import test from 'node:test'

import { runJobReconciliation } from '../src/services/api.ts'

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

const accepted = { identity_job_id: 'irj_x', reconciliation_job_id: 'irj_x', status: 'queued', terminal: false, outcome: 'CREATED' }
const result = {
  ok: true,
  idempotent_reuse: false,
  reconciliation_run_id: 'recon_abc',
  manifest: { reconciliation_run_id: 'recon_abc', candidate_count: 12 },
  run_metrics: { valid_candidates_generated: 12 },
}

test('reconciliation HTTP 202 is polled to completion and resolves with the run result', async () => {
  const { calls, restore } = mockFetch([
    { status: 202, body: accepted },
    { status: 200, body: { ...accepted, status: 'running', progress_pct: 50, current_stage: 'Retrieving, comparing, ranking and constraining candidates' } },
    { status: 200, body: { ...accepted, status: 'completed', terminal: true, progress_pct: 100, result } },
  ])
  try {
    const res = await runJobReconciliation('m1', 'job_1', { reconciliation_mode: 'RETROSPECTIVE', force_rebuild: true } as any, { pollIntervalMs: 1 })
    assert.equal(res.manifest?.reconciliation_run_id, 'recon_abc')
    assert.equal(res.manifest?.candidate_count, 12)
    assert.equal(res.idempotent_reuse, false)
    assert.equal(calls[0].method, 'POST')
    assert.ok(calls[0].url.endsWith('/matches/m1/jobs/job_1/identity/reconciliation'))
    assert.equal(calls[0].body.reconciliation_mode, 'RETROSPECTIVE')
    assert.ok(calls.slice(1).every((c) => c.method === 'GET' && c.url.endsWith('/matches/m1/identity/jobs/irj_x')))
  } finally {
    restore()
  }
})

test('failed or stale reconciliation jobs reject with the persisted error', async () => {
  for (const message of ['STALE_EXECUTION: memory changed', 'MEMORY_STALE: Identity memory is stale']) {
    const { restore } = mockFetch([
      { status: 202, body: accepted },
      { status: 200, body: { ...accepted, status: 'failed', terminal: true, error_message: message } },
    ])
    try {
      await assert.rejects(runJobReconciliation('m1', 'job_1', {} as any, { pollIntervalMs: 1 }), new RegExp(message.split(':')[0]))
    } finally {
      restore()
    }
  }
})

test('interrupted job that is requeued keeps polling; completed reuse (200) and legacy bodies resolve', async () => {
  let mock = mockFetch([
    { status: 202, body: accepted },
    { status: 200, body: { ...accepted, status: 'queued', current_stage: 'Queued (resuming after interruption)' } },
    { status: 200, body: { ...accepted, status: 'completed', terminal: true, result } },
  ])
  try {
    const res = await runJobReconciliation('m1', 'job_1', {} as any, { pollIntervalMs: 1 })
    assert.equal(res.manifest?.reconciliation_run_id, 'recon_abc')
  } finally {
    mock.restore()
  }
  mock = mockFetch([{ status: 200, body: { ok: true, idempotent_reuse: true, manifest: { reconciliation_run_id: 'recon_old' } } }])
  try {
    const res = await runJobReconciliation('m1', 'job_1', { sync: true } as any)
    assert.equal(res.manifest?.reconciliation_run_id, 'recon_old')
    assert.equal(mock.calls.length, 1)
  } finally {
    mock.restore()
  }
})

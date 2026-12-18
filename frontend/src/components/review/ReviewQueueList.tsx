// Phase 9A: proposal queue (left panel). Server-side pagination over the groups route; review-state filtering uses
// the complete review queue (one response for the whole run) with explicit counts, so nothing is silently truncated.
import React, { useEffect, useMemo, useRef, useState } from 'react'
import { fetchProposalGroups, type ProposalGroupRow, type ProposalRunRow } from '../../services/api'
import type { GroupReviewQueue, GroupReviewStateValue } from '../../types'
import { createRequestGuard } from '../../lib/poller'
import { formatGapSeconds, shortId } from '../../lib/identityLabels'
import { buttonCls, ErrorState, LoadingState, MachineStatusBadge, ReviewStateBadge, Tone } from '../common/ui'
import { cn, formatIsoTimestamp } from '../../lib/utils'

export const QUEUE_PAGE_SIZE = 25
const REVIEW_STATES: Array<GroupReviewStateValue | 'ALL' | 'PENDING'> = ['PENDING', 'ALL', 'UNREVIEWED', 'IN_REVIEW', 'DEFERRED', 'PARTIALLY_ACCEPTED', 'ACCEPTED', 'REJECTED']

interface Props {
  matchId: string
  runs: ProposalRunRow[]
  runId: string | null
  onRunChange: (runId: string) => void
  queue: GroupReviewQueue | null
  queueError: string | null
  selectedGroupId: string | null
  onSelectGroup: (groupId: string) => void
  unresolvedCount: number | null
  onOpenPairReview?: () => void
}

export const ReviewQueueList: React.FC<Props> = ({
  matchId, runs, runId, onRunChange, queue, queueError, selectedGroupId, onSelectGroup, unresolvedCount, onOpenPairReview,
}) => {
  const [machineFilter, setMachineFilter] = useState<'ALL' | 'PROPOSED' | 'REVIEW_REQUIRED'>('ALL')
  const [reviewFilter, setReviewFilter] = useState<(typeof REVIEW_STATES)[number]>('ALL')
  const [offset, setOffset] = useState(0)
  const [page, setPage] = useState<{ total: number; groups: ProposalGroupRow[] } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const guard = useRef(createRequestGuard())

  useEffect(() => { setOffset(0) }, [runId, machineFilter, reviewFilter])

  // Server-side page (only when no review-state filter is active).
  useEffect(() => {
    if (!runId || reviewFilter !== 'ALL') return
    const token = guard.current.begin(`${matchId}|${runId}|${machineFilter}|${offset}`)
    const controller = new AbortController()
    setLoading(true)
    setError(null)
    fetchProposalGroups(matchId, runId, { status: machineFilter === 'ALL' ? undefined : machineFilter, limit: QUEUE_PAGE_SIZE, offset }, controller.signal)
      .then((res) => { if (guard.current.isCurrent(token)) setPage({ total: res.total, groups: res.groups }) })
      .catch((err) => { if (guard.current.isCurrent(token) && !controller.signal.aborted) setError(err instanceof Error ? err.message : String(err)) })
      .finally(() => { if (guard.current.isCurrent(token)) setLoading(false) })
    return () => controller.abort()
  }, [matchId, runId, machineFilter, offset, reviewFilter])

  const stateById = useMemo(() => new Map((queue?.groups || []).map((g) => [g.proposal_group_id, g])), [queue])

  // Review-state filter: complete queue, filtered, then paged locally with the true total.
  const filtered = useMemo(() => {
    if (reviewFilter === 'ALL' || !queue) return null
    return queue.groups.filter((g) => (machineFilter === 'ALL' || g.machine_status === machineFilter)
      && (reviewFilter === 'PENDING' ? g.pending : g.review_state === reviewFilter))
  }, [queue, reviewFilter, machineFilter])

  const total = filtered ? filtered.length : page?.total ?? 0
  const rows = filtered
    ? filtered.slice(offset, offset + QUEUE_PAGE_SIZE).map((g) => ({
      proposal_group_id: g.proposal_group_id, proposal_label: g.proposal_label, kind: g.kind, status: g.machine_status,
      effective_status: queue?.freshness.status === 'STALE' ? 'STALE' : g.machine_status, member_count: g.member_count,
      tracklet_ids: g.tracklet_ids, review_flags: [], genuine_gaps: [],
    }))
    : page?.groups ?? []
  const run = runs.find((r) => r.proposal_run_id === runId)

  return (
    <div className="space-y-3">
      <label className="block text-[11px] text-slate-400">Proposal run
        <select aria-label="Proposal run" value={runId || ''} onChange={(e) => onRunChange(e.target.value)}
          className="mt-1 w-full px-2 py-1.5 rounded-md bg-slate-950 border border-slate-700 text-xs text-white">
          {!runs.length && <option value="">No proposal runs</option>}
          {[...runs].reverse().map((r) => (
            <option key={r.proposal_run_id} value={r.proposal_run_id}>
              {shortId(r.proposal_run_id)} · {r.mode} · {r.config?.profile || ''}{r.config?.extended ? ' · multicue' : ''} · {r.freshness?.status || '?'} · {formatIsoTimestamp(r.created_at)}
            </option>
          ))}
        </select>
      </label>
      {run && (
        <div className="flex flex-wrap gap-1.5 text-[11px]">
          <Tone tone={run.freshness?.status === 'CURRENT' ? 'emerald' : 'amber'}>run {run.freshness?.status || 'unknown'}</Tone>
          <Tone tone="slate">{run.mode}</Tone>
          {queue && <Tone tone="slate">{queue.pending_groups} pending / {queue.groups.length} groups</Tone>}
        </div>
      )}
      <div className="grid grid-cols-2 gap-2">
        <label className="text-[11px] text-slate-400">Machine status
          <select value={machineFilter} onChange={(e) => setMachineFilter(e.target.value as any)}
            className="mt-1 w-full px-2 py-1 rounded bg-slate-950 border border-slate-700 text-xs text-white">
            <option value="ALL">All</option><option value="PROPOSED">Proposed</option><option value="REVIEW_REQUIRED">Review required</option>
          </select>
        </label>
        <label className="text-[11px] text-slate-400">Review state
          <select value={reviewFilter} onChange={(e) => setReviewFilter(e.target.value as any)}
            className="mt-1 w-full px-2 py-1 rounded bg-slate-950 border border-slate-700 text-xs text-white">
            {REVIEW_STATES.map((s) => <option key={s} value={s}>{s.replace('_', ' ').toLowerCase()}</option>)}
          </select>
        </label>
      </div>
      {queueError && <ErrorState message={`Review states unavailable: ${queueError}`} />}
      {error ? <ErrorState message={error} /> : loading && !rows.length ? <LoadingState label="Loading groups…" /> : (
        <ul className="space-y-1" aria-label="Proposal groups">
          {rows.length === 0 && <li className="text-[11px] text-slate-500 px-1">{runId ? 'No groups match these filters.' : 'Select a proposal run.'}</li>}
          {rows.map((g) => {
            const state = stateById.get(g.proposal_group_id)
            const active = g.proposal_group_id === selectedGroupId
            return (
              <li key={g.proposal_group_id}>
                <button type="button" onClick={() => onSelectGroup(g.proposal_group_id)} aria-current={active}
                  className={cn('w-full text-left rounded-md border px-2 py-1.5 text-xs focus:outline-none focus-visible:ring-2 focus-visible:ring-rose-400',
                    active ? 'border-rose-600 bg-rose-950/20' : 'border-slate-800 hover:border-slate-600 bg-slate-950/30')}>
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono font-semibold text-indigo-200">{g.proposal_label}</span>
                    <span className="flex gap-1">
                      <MachineStatusBadge status={g.status} stale={g.effective_status === 'STALE'} />
                    </span>
                  </div>
                  <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[11px] text-slate-400">
                    <span>{g.member_count} tracklets</span>
                    {g.genuine_gaps.length > 0 && <span>gaps {g.genuine_gaps.map((x) => formatGapSeconds(x.genuine_gap_seconds)).join(', ')}</span>}
                    {state && <ReviewStateBadge state={state.review_state} />}
                    {state?.canonical_membership === 'ALL_MEMBERS_IN_ONE_IDENTITY' && <Tone tone="emerald">in one identity</Tone>}
                    {state?.canonical_membership === 'PARTIAL_OR_SPLIT' && <Tone tone="sky">partly linked</Tone>}
                    {g.review_flags.length > 0 && <Tone tone="amber" title={g.review_flags.join(', ')}>{g.review_flags.length} flag(s)</Tone>}
                  </div>
                </button>
              </li>
            )
          })}
        </ul>
      )}
      <div className="flex items-center justify-between text-[11px] text-slate-400">
        <span>{total ? `${offset + 1}–${Math.min(offset + QUEUE_PAGE_SIZE, total)} of ${total}` : '0 groups'}</span>
        <span className="flex gap-1">
          <button type="button" className={buttonCls.ghost} disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - QUEUE_PAGE_SIZE))}>Previous</button>
          <button type="button" className={buttonCls.ghost} disabled={offset + QUEUE_PAGE_SIZE >= total} onClick={() => setOffset(offset + QUEUE_PAGE_SIZE)}>Next</button>
        </span>
      </div>
      {unresolvedCount !== null && (
        <div className="rounded-md border border-slate-800 bg-slate-950/30 p-2 text-[11px] text-slate-400">
          {unresolvedCount} tracklets are unresolved by automatic grouping.{' '}
          {onOpenPairReview && <button type="button" className="underline text-slate-200" onClick={onOpenPairReview}>Inspect candidates in pair review</button>}
        </div>
      )}
    </div>
  )
}

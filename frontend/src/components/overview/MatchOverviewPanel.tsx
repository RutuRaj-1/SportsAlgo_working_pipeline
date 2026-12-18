// Phase 9A: match identity dashboard (GET /overview). Machine coverage, human-reviewed coverage and accuracy are
// shown in separate groups with their own denominators. One request at a time; stale responses are discarded.
import React, { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { Gauge } from 'lucide-react'
import { fetchMatchOverviewSignal } from '../../services/api'
import type { MatchOverview } from '../../types'
import { identitySetupState, overviewMetricGroups } from '../../lib/overviewModel'
import { createRequestGuard } from '../../lib/poller'
import { buttonCls, ErrorState, IdCode, LoadingState, MetricTile, Notice, Panel, Tone } from '../common/ui'

interface Props {
  matchId: string
  jobId?: string | null
  proposalRunId?: string | null
  onLoaded?: (ov: MatchOverview) => void
  refreshToken?: number
}

export const MatchOverviewPanel: React.FC<Props> = ({ matchId, jobId, proposalRunId, onLoaded, refreshToken }) => {
  const [overview, setOverview] = useState<MatchOverview | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const guard = useRef(createRequestGuard())

  const load = () => {
    const token = guard.current.begin(`${matchId}|${jobId || ''}|${proposalRunId || ''}`)
    const controller = new AbortController()
    setLoading(true)
    setError(null)
    fetchMatchOverviewSignal(matchId, { jobId: jobId || undefined, proposalRunId: proposalRunId || undefined }, controller.signal)
      .then((ov) => {
        if (!guard.current.isCurrent(token)) return
        setOverview(ov)
        onLoaded?.(ov)
      })
      .catch((err) => {
        if (!guard.current.isCurrent(token) || controller.signal.aborted) return
        setError(err instanceof Error ? err.message : String(err))
      })
      .finally(() => { if (guard.current.isCurrent(token)) setLoading(false) })
    return () => { controller.abort(); guard.current.invalidate() }
  }

  useEffect(() => {
    setOverview(null)
    return load()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [matchId, jobId, proposalRunId, refreshToken])

  if (!overview) {
    return (
      <Panel title="Match identity overview">
        {error ? <ErrorState message={error} onRetry={() => load()} /> : (
          <LoadingState label="Loading match overview…" slowHint="the first request after a backend restart can take 5–15 s" />
        )}
      </Panel>
    )
  }

  const groups = overviewMetricGroups(overview)
  const setup = identitySetupState(overview)
  const wf = overview.workflow as any
  return (
    <Panel
      title={<span className="flex items-center gap-2"><Gauge className="w-4 h-4 text-rose-400" />Match identity overview</span>}
      subtitle={<>
        Job <IdCode id={overview.selected_job_id} /> · proposal run <IdCode id={overview.machine_proposals?.selected_proposal_run_id} />
        {' '}· canonical revision <IdCode id={overview.canonical?.canonical_revision} keep={10} />
      </>}
      actions={<button type="button" className={buttonCls.ghost} onClick={() => load()} disabled={loading}>{loading ? 'Refreshing…' : 'Refresh'}</button>}
    >
      <div className="space-y-4">
        {setup.state !== 'READY' ? (
          <Notice tone="warning">
            {setup.message}{' '}
            {setup.actionTo && <Link className="underline font-semibold" to={`/matches/${matchId}/${setup.actionTo}`}>{setup.actionLabel}</Link>}
          </Notice>
        ) : (
          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-300">
            <Tone tone="emerald">proposals current</Tone>
            {wf?.workflow_id && <span>Workflow <IdCode id={wf.workflow_id} /> <Tone tone={wf.status === 'COMPLETED' ? 'emerald' : 'sky'}>{wf.status}</Tone></span>}
            <Link className={buttonCls.secondary} to={`/matches/${matchId}/review?job=${overview.selected_job_id}&run=${overview.machine_proposals?.selected_proposal_run_id}`}>Open Human Review</Link>
          </div>
        )}
        {groups.map((g) => (
          <div key={g.id} className="space-y-1.5">
            <div className="flex flex-wrap items-baseline gap-2">
              <h3 className="text-xs font-semibold text-slate-200">{g.title}</h3>
              <span className="text-[11px] text-slate-500">{g.subtitle}</span>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2">
              {g.metrics.map((m) => (
                <MetricTile key={m.id} label={m.label} value={m.value} denominator={m.denominator ?? undefined} note={m.note} />
              ))}
            </div>
          </div>
        ))}
        {overview.canonical?.ambiguous_identities?.length ? (
          <Notice tone="warning">
            Conflicted identities (never auto-resolved):{' '}
            {overview.canonical.ambiguous_identities.map((a) => `P${a.display_player_number} (${a.conflict_types.join(', ')})`).join('; ')}
          </Notice>
        ) : null}
        <p className="text-[11px] text-slate-500">{overview.semantics?.machine_vs_canonical} {overview.semantics?.scores}</p>
      </div>
    </Panel>
  )
}

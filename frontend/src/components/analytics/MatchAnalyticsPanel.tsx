// Phase 9B: match analytics dashboard (lazy-loaded). Data: GET /matches/{m}/analytics only. Machine (automatic)
// and human (canonical) coverage stay separate, every ratio shows its denominator, potential consolidation is
// labelled hypothetical, and reappearance series are never presented as recognition successes.
import React, { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { BarChart3 } from 'lucide-react'
import { fetchMatchAnalytics } from '../../services/api'
import type { MatchAnalytics } from '../../types'
import {
  consolidationRows,
  durationText,
  gapTable,
  labelFor,
  ratioText,
  RESOLUTION_LABELS,
  REVIEW_STATE_LABELS,
  seriesTotal,
  UNRESOLVED_REASON_LABELS,
  unsupportedMetricRows,
} from '../../lib/analyticsModel'
import { isAbortError } from '../../lib/loading'
import { formatMediaSeconds } from '../../lib/identityLabels'
import { ErrorState, IdCode, LoadingState, MetricTile, Notice, Panel, Tone } from '../common/ui'
import { BarList } from '../charts/BarList'

export default function MatchAnalyticsPanel({ matchId, jobId, proposalRunId }: { matchId: string; jobId?: string | null; proposalRunId?: string | null }) {
  const [data, setData] = useState<MatchAnalytics | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [retry, setRetry] = useState(0)
  const [elapsed, setElapsed] = useState<number | null>(null)
  const [longOpen, setLongOpen] = useState(false)

  useEffect(() => {
    const ctl = new AbortController()
    const t0 = performance.now()
    setError(null)
    setData(null)
    fetchMatchAnalytics(matchId, { jobId, proposalRunId }, ctl.signal)
      .then((d) => { setData(d); setElapsed(performance.now() - t0) })
      .catch((err) => { if (!isAbortError(err)) setError(err instanceof Error ? err.message : String(err)) })
    return () => ctl.abort()
  }, [matchId, jobId, proposalRunId, retry])

  if (error) return <Panel title="Match analytics"><ErrorState message={error} onRetry={() => setRetry((r) => r + 1)} /></Panel>
  if (!data) return <Panel title="Match analytics"><LoadingState label="Computing analytics…" slowHint="read-only aggregation over Stage 9, evidence, proposals and the canonical projection" /></Panel>

  const c = data.counts
  const d = data.distributions
  const gaps = gapTable(data)
  const insp = (trk: string) => `/matches/${matchId}/inspect?job=${encodeURIComponent(data.job_id)}&tracklet=${encodeURIComponent(trk)}${data.proposal_run_id ? `&run=${encodeURIComponent(data.proposal_run_id)}` : ''}`
  const groupSizes = d.proposal_group_size.rows
  const membership = d.canonical_membership.rows

  return (
    <section className="space-y-4" aria-label="Match analytics" data-testid="match-analytics">
      <Panel
        title={<span className="flex items-center gap-2"><BarChart3 className="w-4 h-4 text-sky-400" />Match analytics</span>}
        subtitle={<>job <IdCode id={data.job_id} /> · proposal run <IdCode id={data.proposal_run_id} /> ({data.proposal_run?.freshness?.status || 'none'}{data.proposal_run?.experimental ? ', EXPERIMENTAL profile' : ''}) · canonical revision <IdCode id={data.canonical_revision} /> · media clock {data.media_clock.status}{elapsed !== null && <> · loaded in {(elapsed / 1000).toFixed(1)} s</>}</>}
      >
        <Notice tone="info">Machine coverage (automatic, unreviewed) and human-confirmed coverage are separate. Neither a group count nor an identity count is the number of players. Recognition accuracy: <strong>{data.recognition_accuracy}</strong>.</Notice>
        <h3 className="mt-3 mb-1.5 text-[11px] uppercase tracking-wide text-slate-500">Tracklets and evidence</h3>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
          <MetricTile label="Stage 9 tracklets" value={c.source_tracklets.value} note={c.source_tracklets.definition} />
          <MetricTile label="Evidence-eligible" value={c.evidence_eligible.value ?? 'Unavailable'} denominator={c.source_tracklets.value} note={c.evidence_eligible.definition} />
          <MetricTile label="Evidence-ineligible" value={c.evidence_ineligible.value ?? 'Unavailable'} denominator={c.source_tracklets.value} note={c.evidence_ineligible.definition} />
          <MetricTile label="Open quality issues" value={c.open_quality_issues.value} note={c.open_quality_issues.definition} />
        </div>
        <h3 className="mt-3 mb-1.5 text-[11px] uppercase tracking-wide text-slate-500">Automatic (machine proposals, not authoritative)</h3>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
          <MetricTile label="Proposal groups" value={c.proposal_groups.value ?? 'No run'} note="Machine suggestions; not a player count." />
          <MetricTile label="Tracklets in proposals" value={c.tracklets_in_proposals.value ?? '—'} denominator={c.source_tracklets.value} note={c.tracklets_in_proposals.definition} />
          <MetricTile label="Unresolved by grouping" value={c.machine_unresolved.value ?? '—'} denominator={c.source_tracklets.value} note={c.machine_unresolved.definition} />
          <MetricTile label="Machine coverage" value={ratioText(c.machine_coverage)} note={c.machine_coverage.definition} />
        </div>
        <p className="mt-1 text-[11px] text-slate-400">Machine coverage of evidence-eligible tracklets: <span className="text-slate-200 tabular-nums">{ratioText(c.machine_coverage_of_eligible)}</span></p>
        <h3 className="mt-3 mb-1.5 text-[11px] uppercase tracking-wide text-slate-500">Human-confirmed (canonical identities)</h3>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
          <MetricTile label="Active canonical identities" value={c.active_canonical_identities.value} note={c.active_canonical_identities.definition} />
          <MetricTile label="Canonical coverage" value={ratioText(c.canonical_coverage)} note={c.canonical_coverage.definition} />
          <MetricTile label="Unresolved canonical tracklets" value={c.canonically_unresolved_tracklets.value} denominator={c.source_tracklets.value} note={c.canonically_unresolved_tracklets.definition} />
          <MetricTile label="Pending group reviews / conflicts" value={`${c.pending_group_reviews.value ?? '—'} / ${c.open_conflicts.value}`} note={`${c.pending_group_reviews.definition} ${c.open_conflicts.definition} Cannot-links: ${c.active_cannot_links.value}.`} />
        </div>
        <details className="mt-3 text-[11px]" data-testid="metric-definitions">
          <summary className="cursor-pointer text-slate-300">Metric definitions</summary>
          <dl className="mt-1 grid grid-cols-1 md:grid-cols-[minmax(0,14rem)_1fr] gap-x-3 gap-y-0.5">
            {Object.entries(c).map(([k, m]) => (
              <React.Fragment key={k}><dt className="text-slate-400">{k.replace(/_/g, ' ')}</dt><dd className="text-slate-500 [overflow-wrap:anywhere]">{m.definition}</dd></React.Fragment>
            ))}
          </dl>
        </details>
      </Panel>

      <Panel title="Tracklet consolidation" subtitle="Hypothetical machine consolidation and reviewed consolidation are different quantities.">
        <div className="overflow-x-auto">
        <table className="w-full text-xs" data-testid="consolidation-table">
          <tbody>
            {consolidationRows(data).map((r) => (
              <tr key={r.label} className="border-t border-slate-800 align-top">
                <th scope="row" className="text-left font-normal py-1.5 pr-3 text-slate-300">{r.label}
                  {r.kind === 'hypothetical' && <Tone tone="amber" className="ml-1">hypothetical</Tone>}
                  {r.kind === 'reviewed' && <Tone tone="emerald" className="ml-1">human-reviewed</Tone>}</th>
                <td className="py-1.5 pr-3 tabular-nums text-white whitespace-nowrap">{r.value}</td>
                <td className="py-1.5 text-[11px] text-slate-500 [overflow-wrap:anywhere]">{r.note}</td>
              </tr>
            ))}
          </tbody>
        </table>
        </div>
      </Panel>

      <Panel title="Distributions" subtitle="Each chart has a table view. Bars are counts; shares use the stated denominator.">
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <BarList title="A. Tracklet resolution (machine × canonical)" rows={d.resolution.rows} labels={RESOLUTION_LABELS} total={d.resolution.total} note={d.resolution.definition} />
          <BarList title="B. Evidence eligibility" rows={d.evidence_status.rows} total={d.evidence_status.total}
            note={<>READY = eligible. {d.evidence_status.stale ? 'Evidence is STALE.' : ''} {d.evidence_status.problem || ''}</>} />
          <BarList title="C. Proposal group size" rows={groupSizes} labels={Object.fromEntries(groupSizes.map((g) => [g.key, `${g.key} tracklets`]))} unit="groups"
            note={d.proposal_group_size.overlapping_tracklets.length ? `Overlapping groups: ${d.proposal_group_size.overlapping_tracklets.join(', ')}` : 'Groups do not overlap.'} emptyText="No proposal groups." />
          <BarList title="D. Canonical identity membership" rows={membership} labels={Object.fromEntries(membership.map((g) => [g.key, `${g.key} tracklets`]))} unit="identities"
            note={`States: ${Object.entries(d.canonical_membership.identities_by_state).map(([k, v]) => `${k} ${v}`).join(', ') || 'none'}`} emptyText="No human-reviewed identities yet." />
          <BarList title="F. Review state of proposal groups (non-authoritative)" rows={d.review_states.rows} labels={REVIEW_STATE_LABELS} unit="groups"
            note={<>Dispositions: {d.dispositions.rows.map((r) => `${r.key} ${r.count}`).join(', ') || 'none'} · batches: {d.review_batches.rows.map((r) => `${r.key} ${r.count}`).join(', ') || 'none'}</>} />
          <BarList title="H. Unresolved reason codes (selected run)" rows={d.unresolved_reasons.rows}
            labels={Object.fromEntries(d.unresolved_reasons.rows.map((r) => [r.key, labelFor(r.key, UNRESOLVED_REASON_LABELS)]))} total={d.unresolved_reasons.total} note={d.unresolved_reasons.definition} />
          <div className="lg:col-span-2">
            <BarList title="G. Processing-stage durations (seconds, recorded)" unit="seconds"
              rows={d.stage_durations.rows.map((r) => ({ key: r.key, count: Math.round(r.seconds * 10) / 10 }))}
              note={<>CV total {durationText(d.stage_durations.cv_total_seconds)} · peak GPU memory {d.stage_durations.peak_vram_mb ?? 'NOT_MEASURED'} MB · peak CPU RAM NOT_MEASURED. {d.stage_durations.definition}</>} />
          </div>
        </div>
      </Panel>

      <Panel title="E. Reappearance gaps" subtitle={d.reappearance_gaps.gap_definition}>
        <div className="overflow-x-auto">
          <table className="w-full text-xs" data-testid="gap-table">
            <caption className="sr-only">Genuine-observation gaps by evaluation stratum and relationship class</caption>
            <thead>
              <tr className="text-[11px] text-slate-500 text-left">
                <th className="font-normal py-1">Stratum</th><th className="font-normal">Bounds (s)</th>
                <th className="font-normal text-right">Candidate relationships</th><th className="font-normal text-right">Machine-selected links</th>
                <th className="font-normal text-right">Human-reviewed identity gaps</th>
              </tr>
            </thead>
            <tbody>
              {gaps.map((g) => (
                <tr key={g.bucketId} className={`border-t border-slate-800 ${g.focus ? 'bg-amber-950/10' : ''}`}>
                  <td className="py-1">{g.label}{g.focus && <Tone tone="amber" className="ml-1">focus</Tone>}</td><td className="text-slate-400">{g.boundary}</td>
                  <td className="text-right tabular-nums">{g.candidate}</td><td className="text-right tabular-nums">{g.selected}</td><td className="text-right tabular-nums">{g.human}</td>
                </tr>
              ))}
              <tr className="border-t border-slate-700 text-slate-400">
                <td className="py-1" colSpan={2}>Total</td>
                <td className="text-right">{seriesTotal(d.reappearance_gaps.series.candidate_relationships)}</td>
                <td className="text-right">{seriesTotal(d.reappearance_gaps.series.machine_selected_links)}</td>
                <td className="text-right">{seriesTotal(d.reappearance_gaps.series.human_reviewed_identity_gaps)}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p className="text-[11px] text-slate-500 mt-2">Candidate counts are relationships the run considered — not successful re-identifications. Independently evaluated relationships: <strong>{d.reappearance_gaps.series.independently_evaluated.status}</strong> ({d.reappearance_gaps.series.independently_evaluated.definition})</p>
        <details className="mt-3 min-w-0" data-testid="long-gaps" onToggle={(e) => setLongOpen((e.target as HTMLDetailsElement).open)}>
          <summary className="cursor-pointer text-xs text-slate-300">Long-gap relationships ≥ 15 s ({data.long_gap_relationships.total}{data.long_gap_relationships.truncated ? ', first 200 shown' : ''})</summary>
          {longOpen && <div className="overflow-x-auto mt-2">
            <table className="w-full text-[11px]">
              <thead><tr className="text-slate-500 text-left"><th className="font-normal">Class</th><th className="font-normal">Earlier (last genuine)</th><th className="font-normal">Later (first genuine)</th><th className="font-normal text-right">Gap</th><th className="font-normal">Decision</th><th className="font-normal text-right">Similarity*</th></tr></thead>
              <tbody>
                {data.long_gap_relationships.rows.map((r, i) => (
                  <tr key={`${r.relationship_id || r.canonical_identity_id}-${i}`} className="border-t border-slate-800">
                    <td className="py-0.5">{r.relationship_class === 'HUMAN_REVIEWED_IDENTITY_GAP' ? <Tone tone="emerald">P{r.display_player_number} reviewed</Tone> : r.relationship_class === 'MACHINE_SELECTED_LINK' ? <Tone tone="indigo">machine-selected</Tone> : <Tone tone="slate">candidate</Tone>}</td>
                    <td><Link className="underline" to={insp(r.earlier_tracklet_id)}>{r.earlier_tracklet_id}</Link> <span className="text-slate-500">{formatMediaSeconds(r.earlier_last_genuine_seconds as number)}</span></td>
                    <td><Link className="underline" to={insp(r.later_tracklet_id)}>{r.later_tracklet_id}</Link> <span className="text-slate-500">{formatMediaSeconds(r.later_first_genuine_seconds as number)}</span></td>
                    <td className="text-right tabular-nums">{r.genuine_gap_seconds?.toFixed(2)} s</td>
                    <td className="text-slate-400" title={r.reasons.join(' | ')}>{r.decision}</td>
                    <td className="text-right tabular-nums text-slate-400">{r.appearance_similarity ?? '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="text-[10px] text-slate-500 mt-1">*Uncalibrated similarity, not a probability. Open a tracklet to see its crops, relationships and source-video seek points.</p>
          </div>}
        </details>
      </Panel>

      <Panel title="Unavailable football metrics" subtitle="Not implemented or not validated; never estimated.">
        <ul className="grid grid-cols-1 md:grid-cols-2 gap-1 text-[11px]">
          {unsupportedMetricRows(data).map((m) => <li key={m.metric} className="text-slate-400"><span className="text-slate-200 capitalize">{m.metric}</span>: {m.reason}</li>)}
        </ul>
        <ul className="mt-2 list-disc pl-4 text-[11px] text-slate-500 space-y-0.5">{data.limitations.map((l) => <li key={l}>{l}</li>)}</ul>
      </Panel>
    </section>
  )
}

// Phase 9B: tracklet identity inspector. Traces one tracklet through tracking -> evidence -> machine proposal ->
// canonical identity -> roster, with the review events and backend reason codes that explain its state. Explanations
// are only the recorded codes (GET /jobs/{job}/tracklets/{trk}/inspect); nothing is inferred beyond them.
import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { ScanSearch } from 'lucide-react'
import { fetchMatchOverviewSignal, fetchTrackletInspection } from '../services/api'
import type { TrackletInspection } from '../types'
import { findingView, inspectionHeadline, reviewLink } from '../lib/inspectorModel'
import { buildLanes } from '../lib/timelineModel'
import { canonicalLabel, formatMediaSeconds, trackletLabel } from '../lib/identityLabels'
import { isAbortError } from '../lib/loading'
import { buttonCls, EmptyState, ErrorState, IdCode, LoadingState, Notice, Panel, Tone, TrackletChip } from '../components/common/ui'
import { CropViewer, EvidenceStrip, MatchVideoPlayer, type VideoHandle } from '../components/media/Media'
import { AppearanceTimeline } from '../components/timeline/AppearanceTimeline'

export const TrackletInspectorPage: React.FC = () => {
  const { matchId } = useParams<{ matchId: string }>()
  const [params, setParams] = useSearchParams()
  const job = params.get('job') || ''
  const tracklet = params.get('tracklet') || ''
  const run = params.get('run') || ''
  const [jobInput, setJobInput] = useState(job)
  const [trkInput, setTrkInput] = useState(tracklet)
  const [data, setData] = useState<TrackletInspection | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [playhead, setPlayhead] = useState<number | null>(null)
  const [crops, setCrops] = useState<Array<{ src: string; caption: string }>>([])
  const video = useRef<VideoHandle>(null)

  // Default job: the overview's selected job (latest completed CV job).
  useEffect(() => {
    if (!matchId || job) return
    const ctl = new AbortController()
    fetchMatchOverviewSignal(matchId, { includeVideoFreshness: false }, ctl.signal)
      .then((o) => { if (o.selected_job_id) setJobInput(o.selected_job_id) }).catch(() => undefined)
    return () => ctl.abort()
  }, [matchId, job])

  useEffect(() => {
    setData(null)
    setError(null)
    if (!matchId || !job || !tracklet) return
    const ctl = new AbortController()
    setLoading(true)
    fetchTrackletInspection(matchId, job, tracklet, { proposalRunId: run || null }, ctl.signal)
      .then(setData)
      .catch((err) => { if (!isAbortError(err)) setError(err instanceof Error ? err.message : String(err)) })
      .finally(() => { if (!ctl.signal.aborted) setLoading(false) })
    return () => ctl.abort()
  }, [matchId, job, tracklet, run])

  const lanes = useMemo(() => (data ? buildLanes([data.timeline]) : []), [data])
  const clockVerified = Boolean(data?.media_clock?.verified)
  const inspect = (trk: string) => setParams((p) => { const n = new URLSearchParams(p); n.set('tracklet', trk); return n })

  if (!matchId) return <EmptyState title="No match selected"><Link className="underline" to="/matches">Choose a match</Link></EmptyState>
  const review = data ? reviewLink(matchId, data) : null
  const otherOf = (r: Record<string, any>) => {
    const mine = `${data?.job_id}/${data?.tracklet_id}`
    return String(r.earlier === mine ? r.later : r.earlier).split('/').pop() as string
  }

  return (
    <div className="space-y-4">
      <header className="space-y-2">
        <h1 className="text-xl font-bold text-white flex items-center gap-2"><ScanSearch className="w-5 h-5 text-rose-400" />Tracklet identity inspector</h1>
        <form className="flex flex-wrap items-end gap-2 text-xs" onSubmit={(e) => { e.preventDefault(); setParams({ job: jobInput.trim(), tracklet: trkInput.trim(), ...(run ? { run } : {}) }) }}>
          <label className="flex flex-col text-slate-400">CV job
            <input value={jobInput} onChange={(e) => setJobInput(e.target.value)} className="mt-0.5 px-2 py-1 rounded bg-slate-950 border border-slate-700 text-white" placeholder="job_…" />
          </label>
          <label className="flex flex-col text-slate-400">Tracklet
            <input value={trkInput} onChange={(e) => setTrkInput(e.target.value)} className="mt-0.5 px-2 py-1 rounded bg-slate-950 border border-slate-700 text-white" placeholder="trk_0015 or 15" />
          </label>
          <button type="submit" className={buttonCls.primary} disabled={!jobInput.trim() || !trkInput.trim()}>Inspect</button>
        </form>
      </header>

      {!job || !tracklet ? <EmptyState title="Choose a tracklet">Enter a CV job and a tracklet ID, or open one from analytics, a timeline or an identity.</EmptyState>
        : error ? <ErrorState message={error} />
          : loading || !data ? <LoadingState label="Tracing the tracklet…" />
            : (
              <>
                <Panel title={<span className="flex flex-wrap items-center gap-2"><TrackletChip id={data.tracklet_id} />
                  <span data-testid="inspector-headline">{inspectionHeadline(data)}</span></span>}
                  subtitle={<>job <IdCode id={data.job_id} /> · local tracker ID {data.local_tracking.source_track_id} (job-scoped, never renumbered) · proposal run <IdCode id={data.proposal.proposal_run_id} /> · canonical revision <IdCode id={data.canonical.canonical_revision} /></>}
                  actions={review && <Link className={buttonCls.secondary} to={review}>Open in Human Review</Link>}>
                  <ul className="space-y-1" data-testid="inspector-findings">
                    {data.findings.map((f, i) => {
                      const v = findingView(f)
                      return (
                        <li key={i} className="text-xs flex flex-wrap items-start gap-2">
                          <Tone tone={v.tone}>{v.title}</Tone>
                          <span className="text-slate-400">{v.explanation}</span>
                          <span className="text-[10px] text-slate-500">source: {v.source}{f.code !== v.title ? ` · ${f.code}` : ''}</span>
                        </li>
                      )
                    })}
                    {!data.findings.length && <li className="text-xs text-slate-500">No reason code was recorded for this tracklet; no explanation is inferred.</li>}
                  </ul>
                </Panel>

                <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
                  <Panel title="Timeline and source video" subtitle={`${data.timeline.genuine_observation_count ?? '—'} genuine observations · ${data.timeline.full_extent?.synthetic_row_count ?? 0} synthetic rows (excluded from visibility)`}>
                    <AppearanceTimeline lanes={lanes} gaps={[]} clockVerified={clockVerified} currentTime={playhead} onSeek={(t) => video.current?.seek(t)} />
                    <div className="mt-2"><MatchVideoPlayer ref={video} matchId={matchId} clockVerified={clockVerified} onTime={setPlayhead} /></div>
                    <div className="flex flex-wrap gap-1 mt-1">
                      {typeof data.timeline.first_genuine_seconds === 'number' && <button type="button" className={buttonCls.ghost} onClick={() => video.current?.seek(data.timeline.first_genuine_seconds)}>▶ first genuine {formatMediaSeconds(data.timeline.first_genuine_seconds)}</button>}
                      {typeof data.timeline.last_genuine_seconds === 'number' && <button type="button" className={buttonCls.ghost} onClick={() => video.current?.seek(data.timeline.last_genuine_seconds)}>▶ last genuine {formatMediaSeconds(data.timeline.last_genuine_seconds)}</button>}
                    </div>
                  </Panel>
                  <Panel title="Evidence and lineage" subtitle={`Evidence status ${data.evidence.evidence_status}${data.evidence.stale ? ' (stale)' : ''}`}>
                    <EvidenceStrip evidence={data.evidence as any} label={trackletLabel(data.tracklet_id)} onEnlarge={(src, caption) => setCrops((c) => [...c, { src, caption }].slice(-4))} />
                    <dl className="mt-3 grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-[11px]">
                      {Object.entries(data.lineage).map(([k, v]) => (
                        <React.Fragment key={k}><dt className="text-slate-500">{k}</dt><dd className="text-slate-300 break-all">{Array.isArray(v) ? (v.length ? v.join(', ') : '—') : String(v ?? '—')}</dd></React.Fragment>
                      ))}
                    </dl>
                  </Panel>
                </div>

                <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
                  <Panel title="Machine proposal (not authoritative)" subtitle={data.proposal.freshness ? `Run ${data.proposal.freshness.status}` : 'No proposal run'}>
                    {data.proposal.groups.map((g) => (
                      <p key={g.proposal_group_id} className="text-xs text-slate-300">In group <strong>{g.proposal_label}</strong> ({g.status}, {g.member_count} tracklets, role {g.role}).</p>
                    ))}
                    {data.proposal.unresolved && <p className="text-xs text-amber-300">Unresolved by the run: {data.proposal.unresolved.reason} · decisions {data.proposal.unresolved.relationship_decisions.join(', ') || 'none'}</p>}
                    <div className="overflow-x-auto mt-2">
                      <table className="w-full text-[11px]" data-testid="inspector-relationships">
                        <thead><tr className="text-left text-slate-500"><th className="font-normal">Other tracklet</th><th className="font-normal">Decision</th><th className="font-normal text-right">Similarity*</th><th className="font-normal text-right">Genuine gap</th><th className="font-normal">Reasons</th></tr></thead>
                        <tbody>{data.proposal.relationships.map((r) => (
                          <tr key={r.relationship_id} className="border-t border-slate-800 align-top">
                            <td className="py-0.5"><button type="button" className="underline" onClick={() => inspect(otherOf(r))}>{otherOf(r)}</button></td>
                            <td>{r.decision}</td><td className="text-right tabular-nums">{r.appearance_similarity ?? '—'}</td>
                            <td className="text-right tabular-nums">{typeof r.genuine_gap_seconds === 'number' ? `${r.genuine_gap_seconds.toFixed(2)} s` : '—'}</td>
                            <td className="text-slate-400">{(r.reasons || []).join(' | ')}</td>
                          </tr>
                        ))}</tbody>
                      </table>
                      <p className="text-[10px] text-slate-500 mt-1">{data.proposal.relationships_total > data.proposal.relationships.length ? `First ${data.proposal.relationships.length} of ${data.proposal.relationships_total} relationships. ` : ''}*Uncalibrated similarity, not a probability. Ranked candidates: <code className="break-all">{data.reconciliation_candidates_route}</code></p>
                    </div>
                  </Panel>
                  <Panel title="Canonical identity and review history" subtitle="Only human review events are authoritative.">
                    {data.canonical.identity ? (
                      <p className="text-xs text-slate-300">Member of <Link className="underline" to={`/matches/${matchId}/identities?identity=${data.canonical.identity.canonical_identity_id}`}>{canonicalLabel(data.canonical.identity.display_player_number)}</Link>{' '}
                        ({data.canonical.identity.state}{data.canonical.identity.roster_binding ? `, roster: ${data.canonical.identity.roster_binding.player_name}` : ', not roster-verified'}) with {data.canonical.identity.member_tracklet_ids.join(', ')}.</p>
                    ) : <p className="text-xs text-slate-400">No canonical identity (state {data.canonical.state}).</p>}
                    {data.cannot_links.length > 0 && <Notice tone="warning">Cannot-link with {data.cannot_links.flatMap((c) => c.tracklets.filter((t) => t.tracklet_id !== data.tracklet_id).map((t) => t.tracklet_id)).join(', ')}</Notice>}
                    <h3 className="text-[11px] uppercase text-slate-500 mt-2">Review events</h3>
                    <ul className="text-[11px] space-y-0.5">{data.review_events.map((e) => (
                      <li key={e.event_id} className="text-slate-300"><Tone tone={e.revoked ? 'slate' : 'sky'}>{e.event_type}{e.revoked ? ' (revoked)' : ''}</Tone> {e.subject_tracklet_id}{e.object_tracklet_id ? ` ↔ ${e.object_tracklet_id}` : ''} · {e.reviewer} · {e.timestamp} <IdCode id={e.event_id} /></li>
                    ))}{!data.review_events.length && <li className="text-slate-500">None.</li>}</ul>
                    <h3 className="text-[11px] uppercase text-slate-500 mt-2">Review-session dispositions (non-authoritative)</h3>
                    <ul className="text-[11px] space-y-0.5">{data.dispositions.map((d) => (
                      <li key={d.disposition_id} className="text-slate-300">{d.action} · {d.proposal_label} · {d.reviewer} · {d.recorded_at}</li>
                    ))}{!data.dispositions.length && <li className="text-slate-500">None.</li>}</ul>
                    {data.review_batches.length > 0 && <p className="text-[11px] text-slate-400 mt-1">Batches: {data.review_batches.map((b) => `${b.batch_id} ${b.batch_status}`).join(', ')}</p>}
                  </Panel>
                </div>
              </>
            )}
      <CropViewer items={crops} onClose={() => setCrops([])} onRemove={(src) => setCrops((c) => c.filter((x) => x.src !== src))} />
    </div>
  )
}

export default TrackletInspectorPage

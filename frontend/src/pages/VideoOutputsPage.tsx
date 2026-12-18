// Phase 9B: RAW / PROPOSED / CANONICAL outputs with an identity-aware comparison player, appearance-timeline
// navigation, provenance and freshness. Renders are explicit (never automatic); stale outputs stay labelled stale and
// remain inspectable as historical; renders never overwrite each other. Comparisons use registered outputs only.
import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom'
import { Clapperboard, Download } from 'lucide-react'
import {
  ApiError,
  fetchCanonicalIdentities,
  fetchCanonicalIdentityTimeline,
  fetchIdentityJobs,
  fetchMatch,
  fetchMatchVideos,
  fetchProposalGroupTimeline,
  fetchProposalGroups,
  fetchProposalRuns,
  requestVideoRender,
  videoDownloadUrl,
  type IdentityJobRow,
  type ProposalRunRow,
} from '../services/api'
import type { JobVideoOutputs, Match, MatchVideosResponse } from '../types'
import { useMatchStore } from '../store/useMatchStore'
import { comparisonCandidates, modeLifecycle, outputStatus, outputsByMode, rerenderAction, VIDEO_MODES, type VideoMode } from '../lib/videoModes'
import { appearanceStops, buildLanes, gapMarkers, type GapMarker, type TimelineLane } from '../lib/timelineModel'
import { canonicalLabel, shortId } from '../lib/identityLabels'
import { isAbortError } from '../lib/loading'
import { buttonCls, Dialog, EmptyState, ErrorState, IdCode, LoadingState, Notice, Panel, Tone } from '../components/common/ui'
import { ComparisonPlayer, type ComparisonHandle } from '../components/video/ComparisonPlayer'
import { AppearanceTimeline } from '../components/timeline/AppearanceTimeline'
import { formatIsoTimestamp } from '../lib/utils'

const STATUS_TONE = { CURRENT: 'emerald', STALE: 'amber', HISTORICAL: 'slate', CORRUPT: 'rose', UNKNOWN: 'slate' } as const
const LIFECYCLE_TONE = { CURRENT: 'emerald', STALE: 'amber', UNAVAILABLE: 'slate', RENDERING: 'sky', FAILED: 'rose', CORRUPT: 'rose' } as const

export const VideoOutputsPage: React.FC = () => {
  const { matchId: routeMatchId } = useParams<{ matchId: string }>()
  const { activeMatchId, setActiveMatch } = useMatchStore()
  const matchId = routeMatchId || activeMatchId
  const [params, setParams] = useSearchParams()
  const [match, setMatch] = useState<Match | null>(null)
  const [videos, setVideos] = useState<MatchVideosResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [renderJobs, setRenderJobs] = useState<IdentityJobRow[]>([])
  const [runs, setRuns] = useState<ProposalRunRow[]>([])
  const [renderDialog, setRenderDialog] = useState<null | { mode: VideoMode; runId?: string }>(null)
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState<{ tone: 'success' | 'error' | 'info'; text: string } | null>(null)
  const [refresh, setRefresh] = useState(0)
  const [identities, setIdentities] = useState<Array<{ id: string; label: string }>>([])
  const [groups, setGroups] = useState<Array<{ id: string; label: string }>>([])
  const [groupsTotal, setGroupsTotal] = useState(0)
  const [nav, setNav] = useState<null | { lanes: TimelineLane[]; gaps: GapMarker[]; title: string; clockVerified: boolean }>(null)
  const [navError, setNavError] = useState<string | null>(null)
  const [playhead, setPlayhead] = useState<number | null>(null)
  const player = useRef<ComparisonHandle>(null)
  const navigate = useNavigate()

  useEffect(() => {
    if (!matchId) return
    fetchMatch(matchId).then((m) => { setMatch(m); setActiveMatch(m) }).catch(() => undefined)
  }, [matchId])

  useEffect(() => {
    if (!matchId) return
    let alive = true
    setError(null)
    fetchMatchVideos(matchId)
      .then((v) => { if (alive) setVideos(v) })
      .catch((err) => { if (alive) setError(err instanceof Error ? err.message : String(err)) })
    fetchIdentityJobs(matchId).then((jobs) => { if (alive) setRenderJobs(jobs.filter((j) => j.job_type === 'video_render')) }).catch(() => undefined)
    return () => { alive = false }
  }, [matchId, refresh])

  const jobId = params.get('job') || videos?.jobs[videos.jobs.length - 1]?.job_id || null
  const job: JobVideoOutputs | undefined = videos?.jobs.find((j) => j.job_id === jobId)
  const currentRun = [...runs].reverse().find((r) => r.freshness?.status === 'CURRENT') || null
  const runId = params.get('run') || currentRun?.proposal_run_id || null

  useEffect(() => {
    if (!matchId || !jobId) return
    fetchProposalRuns(matchId, jobId).then((r) => setRuns(r.runs)).catch(() => setRuns([]))
  }, [matchId, jobId, refresh])

  // Navigation sources: canonical identities (human-reviewed) and machine proposal groups of the selected run.
  useEffect(() => {
    if (!matchId) return
    fetchCanonicalIdentities(matchId, { limit: 200 }).then((r) => setIdentities(r.identities.map((i) => ({
      id: i.canonical_identity_id, label: `${canonicalLabel(i.display_player_number)} · ${i.state}` })))).catch(() => setIdentities([]))
  }, [matchId, refresh])
  useEffect(() => {
    if (!matchId || !runId) { setGroups([]); return }
    const ctl = new AbortController()
    fetchProposalGroups(matchId, runId, { limit: 200 }, ctl.signal).then((r) => { setGroupsTotal(r.total); setGroups(r.groups.map((g) => ({
      id: g.proposal_group_id, label: `${g.proposal_label} (machine proposal, ${g.member_count} tracklets)` }))) }).catch(() => setGroups([]))
    return () => ctl.abort()
  }, [matchId, runId])

  const navIdentity = params.get('identity')
  const navGroup = params.get('group')
  useEffect(() => {
    setNav(null)
    setNavError(null)
    if (!matchId || (!navIdentity && !(navGroup && runId))) return
    const ctl = new AbortController()
    const load = navIdentity
      ? fetchCanonicalIdentityTimeline(matchId, navIdentity).then((t) => ({
        lanes: buildLanes(t.appearances || []), gaps: gapMarkers(t.gaps || []), clockVerified: Boolean(t.media_clock?.verified),
        title: `${canonicalLabel(t.identity?.display_player_number)} (human-reviewed, ${t.identity?.state})` }))
      : fetchProposalGroupTimeline(matchId, runId as string, navGroup as string).then((t) => ({
        lanes: buildLanes(t.members || []), gaps: gapMarkers(t.gaps || []), clockVerified: Boolean((t as any).media_clock?.verified),
        title: `${t.proposal_label} (machine proposal — not authoritative)` }))
    load.then((n) => { if (!ctl.signal.aborted) setNav(n) })
      .catch((err) => { if (!ctl.signal.aborted && !isAbortError(err)) setNavError(err instanceof Error ? err.message : String(err)) })
    return () => ctl.abort()
  }, [matchId, navIdentity, navGroup, runId])

  // Bounded polling of active render jobs only (stops when none is active).
  const activeRenders = renderJobs.filter((j) => !j.terminal)
  useEffect(() => {
    if (!matchId || !activeRenders.length) return
    const t = window.setTimeout(() => setRefresh((r) => r + 1), 5000)
    return () => window.clearTimeout(t)
  }, [matchId, activeRenders.length, refresh])

  const byMode = useMemo(() => outputsByMode(job?.videos || []), [job])
  const candidates = useMemo(() => (matchId ? comparisonCandidates(job, videos?.source_video, matchId) : { playable: [], excluded: [] }), [job, videos, matchId])
  const initialKeys = useMemo(() => {
    const requested = (params.get('panes') || '').split(',').filter(Boolean)
    if (requested.length) return requested
    const cur = (mode: string) => candidates.playable.find((c) => c.output.mode === mode && c.status === 'CURRENT')?.output.key
    return [cur('CANONICAL') || cur('PROPOSED') || cur('RAW') || 'source', 'source'].filter((k, i, a) => k && a.indexOf(k) === i) as string[]
  }, [candidates])
  const stops = useMemo(() => (nav ? appearanceStops(nav.lanes) : []), [nav])
  const jobClockVerified = Boolean(job?.media_clock?.verified)

  // Deep link: ?t=seconds seeks once the player is ready.
  const tParam = params.get('t')
  useEffect(() => {
    if (!tParam || !player.current) return
    const t = Number(tParam)
    if (Number.isFinite(t)) window.setTimeout(() => player.current?.seek(t), 300)
  }, [tParam, candidates.playable.length])

  const submitRender = async () => {
    if (!renderDialog || !matchId || !jobId) return
    setBusy(true)
    try {
      const res = await requestVideoRender(matchId, jobId, { mode: renderDialog.mode, ...(renderDialog.runId ? { proposal_run_id: renderDialog.runId } : {}) })
      setNotice({ tone: 'success', text: `${renderDialog.mode} render ${res.outcome || 'submitted'} (${res.render_job_id || res.identity_job_id || res.render_id || ''}). It runs in the background (~2.7× video length on CPU).` })
      setRenderDialog(null)
      setRefresh((r) => r + 1)
    } catch (err) {
      setNotice({ tone: 'error', text: err instanceof ApiError ? `${err.code || err.status}: ${err.message}` : String(err) })
    } finally {
      setBusy(false)
    }
  }

  const setNavParam = (key: 'identity' | 'group', value: string) => setParams((p) => {
    const n = new URLSearchParams(p)
    n.delete('identity')
    n.delete('group')
    if (value) n.set(key, value)
    return n
  })

  if (!matchId) return <EmptyState title="No match selected"><Link className="underline" to="/matches">Choose a match</Link></EmptyState>

  return (
    <div className="space-y-4">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div className="min-w-0">
          <h1 className="text-xl font-bold text-white flex items-center gap-2"><Clapperboard className="w-5 h-5 text-rose-400" />Annotated video outputs</h1>
          <p className="text-xs text-slate-400">{match?.name || matchId} · job <IdCode id={jobId} /> · compare the source, RAW, PROPOSED and CANONICAL outputs at the same media time. Renders are never started automatically.</p>
        </div>
        {videos && videos.jobs.length > 1 && (
          <select aria-label="CV job" value={jobId || ''} onChange={(e) => setParams({ job: e.target.value })}
            className="px-2 py-1.5 rounded bg-slate-950 border border-slate-700 text-xs text-white">
            {videos.jobs.map((j) => <option key={j.job_id} value={j.job_id}>{j.job_id}</option>)}
          </select>
        )}
      </header>
      {notice && <Notice tone={notice.tone}>{notice.text}</Notice>}
      {error ? <ErrorState message={error} onRetry={() => setRefresh((r) => r + 1)} /> : !videos ? (
        <LoadingState label="Loading video registry…" slowHint="freshness is checked for every output" />
      ) : !job ? <EmptyState title="No completed CV job">Process a video first.</EmptyState> : (
        <>
          <Panel title="Comparison player"
            subtitle={<>Media clock of job <IdCode id={job.job_id} />: <Tone tone={jobClockVerified ? 'emerald' : 'amber'}>{job.media_clock?.status || 'UNKNOWN'}</Tone>
              {' '}Only outputs of this job and its registered source video are offered; outputs from other jobs are never compared as synchronised.</>}>
            {candidates.excluded.length > 0 && <Notice tone="warning">{candidates.excluded.map((e) => e.reason).join(' · ')}</Notice>}
            {candidates.playable.length === 0 ? <EmptyState title="Nothing playable">No source video or verified output is available for this job.</EmptyState> : (
              <ComparisonPlayer ref={player} key={`${job.job_id}|${params.get('panes') || ''}|${candidates.playable.map((c) => c.output.key).join(',')}`}
                matchId={matchId} candidates={candidates.playable} initialKeys={initialKeys} stops={stops}
                clockVerified={jobClockVerified} onTime={setPlayhead} />
            )}
            <div className="mt-3 border-t border-slate-800 pt-3 space-y-2">
              <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-400">
                <span>Navigate appearances of</span>
                <select aria-label="Navigate by canonical identity" value={navIdentity || ''} onChange={(e) => setNavParam('identity', e.target.value)}
                  className="px-1.5 py-1 rounded bg-slate-900 border border-slate-700 text-white">
                  <option value="">— canonical identity —</option>
                  {identities.map((i) => <option key={i.id} value={i.id}>{i.label}</option>)}
                </select>
                <span>or</span>
                <select aria-label="Navigate by proposal group" value={navGroup || ''} onChange={(e) => setNavParam('group', e.target.value)}
                  className="px-1.5 py-1 rounded bg-slate-900 border border-slate-700 text-white" disabled={!groups.length}>
                  <option value="">— machine proposal group —</option>
                  {groups.map((g) => <option key={g.id} value={g.id}>{g.label}</option>)}
                </select>
                {groupsTotal > groups.length && <span data-testid="groups-truncated">first {groups.length} of {groupsTotal} groups listed — <Link className="underline" to={`/matches/${matchId}/review?tab=group&job=${job.job_id}&run=${runId}`}>browse all in Human Review</Link></span>}
              </div>
              {navError && <ErrorState message={navError} />}
              {nav && <AppearanceTimeline title={nav.title} lanes={nav.lanes} gaps={nav.gaps} clockVerified={nav.clockVerified}
                currentTime={playhead} onSeek={(t) => player.current?.seek(t)}
                onLaneClick={(trk) => navigate(`/matches/${matchId}/inspect?job=${encodeURIComponent(job.job_id)}&tracklet=${trk}`)} />}
            </div>
          </Panel>

          <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
            {(Object.keys(VIDEO_MODES) as VideoMode[]).map((mode) => {
              const life = modeLifecycle(job, mode, renderJobs as any, mode === 'PROPOSED' ? currentRun?.proposal_run_id : null)
              const action = rerenderAction(life.status, mode, Boolean(currentRun))
              return (
                <Panel key={mode} title={VIDEO_MODES[mode].label} subtitle={VIDEO_MODES[mode].description}
                  actions={<Tone tone={LIFECYCLE_TONE[life.status]}>{life.status.toLowerCase()}</Tone>}>
                  <div data-testid={`mode-${mode}`} data-lifecycle={life.status}>
                    {life.detail && <p className="text-[11px] text-slate-400 mb-1.5">{life.detail}</p>}
                    <ul className="space-y-1.5">
                      {byMode[mode].length === 0 && <li className="text-[11px] text-slate-500">No {mode} output rendered.</li>}
                      {byMode[mode].map((row) => {
                        const st = outputStatus(row)
                        return (
                          <li key={row.render_id} className="rounded border border-slate-800 p-2 text-[11px] space-y-1" data-render={row.render_id} data-status={st}>
                            <div className="flex flex-wrap items-center justify-between gap-1">
                              <IdCode id={row.render_id} keep={10} />
                              <Tone tone={STATUS_TONE[st]}>{st.toLowerCase()}</Tone>
                            </div>
                            <div className="text-slate-500">{formatIsoTimestamp(row.created_at)}
                              {row.proposal_run_id && <> · run <IdCode id={row.proposal_run_id} /></>}
                              {row.canonical_revision && <> · rev <IdCode id={row.canonical_revision} /></>}
                              {row.output?.frame_count ? ` · ${row.output.frame_count} frames` : ''}
                              {row.media_timing?.timing ? ` · ${row.media_timing.timing === 'SOURCE_FRAME_RATE_PRESERVED' ? 'source timing' : 'nominal re-timed'}` : ''}</div>
                            {st === 'STALE' && <div className="text-amber-300">Stale (historical, kept): {row.freshness?.changed_dependencies.join(', ')}</div>}
                            <div className="flex gap-1">
                              <a className={buttonCls.ghost} href={videoDownloadUrl(row.download_url)} download><Download className="w-3 h-3" />Download</a>
                              {st !== 'CORRUPT' && <button type="button" className={buttonCls.ghost}
                                onClick={() => setParams((p) => { const n = new URLSearchParams(p); n.set('panes', [row.render_id, 'source'].join(',')); return n })}>Compare with source</button>}
                            </div>
                          </li>
                        )
                      })}
                    </ul>
                    <div className="mt-2">
                      <button type="button" className={buttonCls.secondary} disabled={!action.allowed} title={action.reason || ''}
                        onClick={() => setRenderDialog({ mode, runId: mode === 'PROPOSED' ? currentRun?.proposal_run_id : undefined })}>{action.label}…</button>
                      {action.reason && <p className="text-[10px] text-slate-500 mt-1">{action.reason}</p>}
                    </div>
                  </div>
                </Panel>
              )
            })}
          </div>
          <Panel title="Render jobs" subtitle="Background renders (irv_ jobs). Polled only while one is active.">
            {renderJobs.length === 0 ? <p className="text-[11px] text-slate-500">No render jobs yet.</p> : (
              <ul className="space-y-1 text-[11px]">
                {[...renderJobs].reverse().slice(0, 10).map((j) => (
                  <li key={j.identity_job_id} className="flex flex-wrap items-center gap-2 text-slate-300">
                    <IdCode id={j.identity_job_id} /><Tone tone={j.status === 'completed' ? 'emerald' : j.status === 'failed' ? 'rose' : 'sky'}>{j.status}</Tone>
                    <span className="text-slate-500">{(j.configuration as any)?.mode || ''} {j.current_stage || ''}{typeof j.progress_pct === 'number' && !j.terminal ? ` · ${j.progress_pct}%` : ''}</span>
                    {j.status === 'failed' && <span className="text-rose-300">{j.error_message}</span>}
                  </li>
                ))}
              </ul>
            )}
          </Panel>
        </>
      )}
      <Dialog open={Boolean(renderDialog)} title={`Render ${renderDialog?.mode || ''} video`} onClose={() => setRenderDialog(null)}
        footer={<>
          <button type="button" className={buttonCls.secondary} onClick={() => setRenderDialog(null)}>Cancel</button>
          <button type="button" className={buttonCls.primary} disabled={busy} onClick={submitRender}>Start render</button>
        </>}>
        {renderDialog && <p>{VIDEO_MODES[renderDialog.mode].description}</p>}
        {renderDialog?.mode === 'PROPOSED' && (
          <label className="block">Proposal run
            <select value={renderDialog.runId || ''} onChange={(e) => setRenderDialog({ ...renderDialog, runId: e.target.value })} className="mt-1 w-full px-2 py-1 rounded bg-slate-950 border border-slate-700">
              {runs.filter((r) => r.freshness?.status === 'CURRENT').map((r) => <option key={r.proposal_run_id} value={r.proposal_run_id}>{shortId(r.proposal_run_id)} · {r.mode}</option>)}
            </select>
          </label>
        )}
        <p className="text-slate-400">The render runs in the background on CPU (about 2.7× the video length). Existing outputs are kept as historical; an identical request reuses the existing output.</p>
      </Dialog>
    </div>
  )
}

export default VideoOutputsPage

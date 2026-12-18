// Phase 9A: RAW / PROPOSED / CANONICAL video outputs (Phase 8B registry). Renders are explicit; stale outputs stay
// labelled stale; renders never overwrite each other. The comparison player and exports are Phase 9B.
import React, { useEffect, useMemo, useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { Clapperboard } from 'lucide-react'
import {
  ApiError,
  fetchIdentityJobs,
  fetchMatch,
  fetchMatchVideos,
  fetchProposalRuns,
  requestVideoRender,
  videoDownloadUrl,
  type IdentityJobRow,
  type ProposalRunRow,
} from '../services/api'
import type { JobVideoOutputs, Match, MatchVideosResponse, VideoOutputRow } from '../types'
import { useMatchStore } from '../store/useMatchStore'
import { outputStatus, outputsByMode, VIDEO_MODES, type VideoMode } from '../lib/videoModes'
import { shortId } from '../lib/identityLabels'
import { buttonCls, Dialog, EmptyState, ErrorState, IdCode, LoadingState, Notice, Panel, Tone } from '../components/common/ui'
import { MatchVideoPlayer } from '../components/media/Media'
import { formatIsoTimestamp } from '../lib/utils'

const STATUS_TONE = { CURRENT: 'emerald', STALE: 'amber', HISTORICAL: 'slate', CORRUPT: 'rose', UNKNOWN: 'slate' } as const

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
  const [playing, setPlaying] = useState<VideoOutputRow | null>(null)
  const [showSource, setShowSource] = useState(false)
  const [renderDialog, setRenderDialog] = useState<null | { mode: VideoMode; runId?: string }>(null)
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState<{ tone: 'success' | 'error' | 'info'; text: string } | null>(null)
  const [refresh, setRefresh] = useState(0)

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
  useEffect(() => {
    if (!matchId || !jobId) return
    fetchProposalRuns(matchId, jobId).then((r) => setRuns(r.runs)).catch(() => setRuns([]))
  }, [matchId, jobId, refresh])

  // Bounded polling of active render jobs only (stops when none is active).
  const activeRenders = renderJobs.filter((j) => !j.terminal)
  useEffect(() => {
    if (!matchId || !activeRenders.length) return
    const t = window.setTimeout(() => setRefresh((r) => r + 1), 5000)
    return () => window.clearTimeout(t)
  }, [matchId, activeRenders.length, refresh])

  const byMode = useMemo(() => outputsByMode(job?.videos || []), [job])

  const submitRender = async () => {
    if (!renderDialog || !matchId || !jobId) return
    setBusy(true)
    try {
      const res = await requestVideoRender(matchId, jobId, { mode: renderDialog.mode, ...(renderDialog.runId ? { proposal_run_id: renderDialog.runId } : {}) })
      setNotice({ tone: 'success', text: `${renderDialog.mode} render ${res.outcome || 'submitted'} (${res.render_job_id || res.render_id || ''}). It runs in the background (~2.7× video length on CPU).` })
      setRenderDialog(null)
      setRefresh((r) => r + 1)
    } catch (err) {
      setNotice({ tone: 'error', text: err instanceof ApiError ? `${err.code || err.status}: ${err.message}` : String(err) })
    } finally {
      setBusy(false)
    }
  }

  if (!matchId) return <EmptyState title="No match selected"><Link className="underline" to="/matches">Choose a match</Link></EmptyState>

  return (
    <div className="space-y-4">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white flex items-center gap-2"><Clapperboard className="w-5 h-5 text-rose-400" />Annotated video outputs</h1>
          <p className="text-xs text-slate-400">{match?.name || matchId} · job <IdCode id={jobId} /> · three separate modes; renders are never started automatically.</p>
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
      ) : (
        <>
          {playing && (
            <Panel title={`${VIDEO_MODES[playing.mode].label} · ${shortId(playing.render_id)}`}
              subtitle={<><Tone tone={STATUS_TONE[outputStatus(playing)]}>{outputStatus(playing)}</Tone>{' '}
                {outputStatus(playing) === 'STALE' && 'This output no longer matches the current identity state.'}</>}
              actions={<button type="button" className={buttonCls.ghost} onClick={() => setPlaying(null)}>Close</button>}>
              <MatchVideoPlayer matchId={matchId} downloadUrl={playing.download_url} title={VIDEO_MODES[playing.mode].description} />
            </Panel>
          )}
          <Panel title="Source video">
            {videos.source_video.available ? (
              <div className="flex flex-wrap items-center gap-3 text-xs text-slate-300">
                <span>{videos.source_video.original_filename}</span>
                <span className="text-slate-500">{videos.source_video.width}×{videos.source_video.height} · {videos.source_video.fps} fps · {videos.source_video.frame_count} frames</span>
                <button type="button" className={buttonCls.secondary} onClick={() => setShowSource(!showSource)} aria-expanded={showSource}>
                  {showSource ? 'Hide source video' : 'Play source video'}</button>
              </div>
            ) : <Notice tone="warning">Source video unavailable: {videos.source_video.reason}</Notice>}
            {showSource && videos.source_video.available && <div className="mt-3"><MatchVideoPlayer matchId={matchId} title="Registered source video (HTTP byte ranges)" /></div>}
          </Panel>
          {!job ? <EmptyState title="No completed CV job">Process a video first.</EmptyState> : (
            <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
              {(Object.keys(VIDEO_MODES) as VideoMode[]).map((mode) => (
                <Panel key={mode} title={VIDEO_MODES[mode].label} subtitle={VIDEO_MODES[mode].description}
                  actions={<Tone tone={job.modes[mode]?.status === 'CURRENT' ? 'emerald' : job.modes[mode]?.status === 'STALE_ONLY' ? 'amber' : 'slate'}>
                    {(job.modes[mode]?.status || 'NOT_RENDERED').replace('_', ' ').toLowerCase()}</Tone>}>
                  <ul className="space-y-1.5">
                    {byMode[mode].length === 0 && <li className="text-[11px] text-slate-500">No {mode} output rendered.</li>}
                    {byMode[mode].map((row) => {
                      const st = outputStatus(row)
                      return (
                        <li key={row.render_id} className="rounded border border-slate-800 p-2 text-[11px] space-y-1">
                          <div className="flex flex-wrap items-center justify-between gap-1">
                            <IdCode id={row.render_id} keep={10} />
                            <Tone tone={STATUS_TONE[st]}>{st.toLowerCase()}</Tone>
                          </div>
                          <div className="text-slate-500">{formatIsoTimestamp(row.created_at)}
                            {row.proposal_run_id && <> · run <IdCode id={row.proposal_run_id} /></>}
                            {row.canonical_revision && <> · rev <IdCode id={row.canonical_revision} /></>}
                            {row.output?.frame_count ? ` · ${row.output.frame_count} frames` : ''}</div>
                          {st === 'STALE' && <div className="text-amber-300">Stale: {row.freshness?.changed_dependencies.join(', ')}</div>}
                          <div className="flex gap-1">
                            <button type="button" className={buttonCls.ghost} disabled={st === 'CORRUPT'} onClick={() => setPlaying(row)}>Play</button>
                            <a className={buttonCls.ghost} href={videoDownloadUrl(row.download_url)} download>Download</a>
                          </div>
                        </li>
                      )
                    })}
                  </ul>
                  <div className="mt-2">
                    {mode === 'PROPOSED' ? (
                      <button type="button" className={buttonCls.secondary} disabled={!runs.some((r) => r.freshness?.status === 'CURRENT')}
                        onClick={() => setRenderDialog({ mode, runId: [...runs].reverse().find((r) => r.freshness?.status === 'CURRENT')?.proposal_run_id })}>Render PROPOSED…</button>
                    ) : (
                      <button type="button" className={buttonCls.secondary} onClick={() => setRenderDialog({ mode })}>
                        {mode === 'CANONICAL' && job.modes.CANONICAL?.status === 'STALE_ONLY' ? 'Refresh CANONICAL render…' : `Render ${mode}…`}
                      </button>
                    )}
                  </div>
                </Panel>
              ))}
            </div>
          )}
          <Panel title="Render jobs" subtitle="Background renders (irv_ jobs). Polled only while one is active.">
            {renderJobs.length === 0 ? <p className="text-[11px] text-slate-500">No render jobs yet.</p> : (
              <ul className="space-y-1 text-[11px]">
                {[...renderJobs].reverse().slice(0, 10).map((j) => (
                  <li key={j.identity_job_id} className="flex flex-wrap items-center gap-2 text-slate-300">
                    <IdCode id={j.identity_job_id} /><Tone tone={j.status === 'completed' ? 'emerald' : j.status === 'failed' ? 'rose' : 'sky'}>{j.status}</Tone>
                    <span className="text-slate-500">{(j.configuration as any)?.mode || ''} {j.current_stage || ''}{typeof j.progress_pct === 'number' && !j.terminal ? ` · ${j.progress_pct}%` : ''}</span>
                    {j.status === 'failed' && <span className="text-rose-300">{j.error_message}</span>}
                    {j.status === 'failed' && <button type="button" className={buttonCls.ghost} onClick={() => setRenderDialog({ mode: ((j.configuration as any)?.mode || 'RAW') as VideoMode, runId: (j.configuration as any)?.proposal_run_id })}>Retry render…</button>}
                  </li>
                ))}
              </ul>
            )}
          </Panel>
          <p className="text-[11px] text-slate-500">Side-by-side comparison, advanced timelines and export arrive in Phase 9B.</p>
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
        <p className="text-slate-400">The render runs in the background on CPU (about 2.7× the video length). Existing outputs are kept; an identical request reuses the existing output.</p>
      </Dialog>
    </div>
  )
}

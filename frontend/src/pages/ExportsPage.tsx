// Phase 9B: structured exports and the operator report. Every export is collected page by page from the backend's
// revision-pinned export route and aborts if the source changes mid-export; nothing is silently truncated. Files are
// built in the browser from fetched data only (no renders, no filesystem paths, no embeddings).
import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { FileDown, FileText, Printer } from 'lucide-react'
import {
  fetchCanonicalIdentities,
  fetchExportCatalog,
  fetchExportPage,
  fetchMatchAnalytics,
  fetchMatchOverviewSignal,
  fetchMatchVideos,
  fetchProposalRuns,
  videoDownloadUrl,
  type ProposalRunRow,
} from '../services/api'
import type { ExportCatalog, MatchOverview, MatchVideosResponse } from '../types'
import {
  buildReportMarkdown,
  collectExport,
  downloadText,
  exportCsv,
  exportFilename,
  ExportIntegrityError,
  exportJson,
  exportMetadata,
  selectionText,
  type CollectedExport,
} from '../lib/exportModel'
import { outputStatus } from '../lib/videoModes'
import { canonicalLabel, shortId } from '../lib/identityLabels'
import { isAbortError } from '../lib/loading'
import { buttonCls, EmptyState, ErrorState, IdCode, LoadingState, Notice, Panel, Tone } from '../components/common/ui'

type Selection = 'ALL' | 'PLAYERS' | 'INTERVAL'
const DEFAULT_PAGE_SIZE = 1000

export const ExportsPage: React.FC = () => {
  const { matchId } = useParams<{ matchId: string }>()
  const [searchParams] = useSearchParams()
  // Page size of the pinned multi-page collection (bounded; ?pageSize= for diagnostics). Records are never truncated.
  const PAGE_SIZE = Math.min(5000, Math.max(50, Number(searchParams.get('pageSize')) || DEFAULT_PAGE_SIZE))
  const [catalog, setCatalog] = useState<ExportCatalog | null>(null)
  const [overview, setOverview] = useState<MatchOverview | null>(null)
  const [videos, setVideos] = useState<MatchVideosResponse | null>(null)
  const [runs, setRuns] = useState<ProposalRunRow[]>([])
  const [identities, setIdentities] = useState<Array<{ id: string; label: string }>>([])
  const [error, setError] = useState<string | null>(null)
  const [jobId, setJobId] = useState('')
  const [runId, setRunId] = useState('')
  const [selection, setSelection] = useState<Selection>('ALL')
  const [players, setPlayers] = useState<string[]>([])
  const [start, setStart] = useState('')
  const [end, setEnd] = useState('')
  const [prepared, setPrepared] = useState<Record<string, CollectedExport>>({})
  const [progress, setProgress] = useState<Record<string, string>>({})
  const [failures, setFailures] = useState<Record<string, string>>({})
  const [report, setReport] = useState<string | null>(null)
  const [reportBusy, setReportBusy] = useState(false)
  const aborts = useRef(new Map<string, AbortController>())

  useEffect(() => () => { for (const c of aborts.current.values()) c.abort() }, [])
  useEffect(() => {
    if (!matchId) return
    const ctl = new AbortController()
    Promise.all([fetchExportCatalog(matchId, ctl.signal), fetchMatchOverviewSignal(matchId, { includeVideoFreshness: false }, ctl.signal)])
      .then(([c, o]) => { setCatalog(c); setOverview(o); setJobId((j) => j || o.selected_job_id || '') })
      .catch((err) => { if (!isAbortError(err)) setError(err instanceof Error ? err.message : String(err)) })
    fetchCanonicalIdentities(matchId, { limit: 200 }).then((r) => setIdentities(r.identities.map((i) => ({ id: i.canonical_identity_id, label: `${canonicalLabel(i.display_player_number)} · ${i.state}` })))).catch(() => undefined)
    fetchMatchVideos(matchId).then(setVideos).catch(() => setVideos(null))
    return () => ctl.abort()
  }, [matchId])
  useEffect(() => {
    if (!matchId || !jobId) return
    fetchProposalRuns(matchId, jobId).then((r) => setRuns(r.runs)).catch(() => setRuns([]))
  }, [matchId, jobId])

  const scopeKey = `${jobId}|${runId}|${selection}|${players.join(',')}|${start}|${end}`
  useEffect(() => { setPrepared({}); setFailures({}) }, [scopeKey])

  const query = useMemo(() => ({
    jobId: jobId || null, proposalRunId: runId || null,
    canonicalIdentityIds: selection === 'PLAYERS' ? players : undefined,
    startSeconds: selection === 'INTERVAL' && start !== '' ? Number(start) : null,
    endSeconds: selection === 'INTERVAL' && end !== '' ? Number(end) : null,
  }), [jobId, runId, selection, players, start, end])

  const prepare = async (dataset: string) => {
    if (!matchId) return
    aborts.current.get(dataset)?.abort()
    const ctl = new AbortController()
    aborts.current.set(dataset, ctl)
    setFailures((f) => ({ ...f, [dataset]: '' }))
    setProgress((p) => ({ ...p, [dataset]: 'starting…' }))
    try {
      const result = await collectExport((offset, limit, signal) => fetchExportPage(matchId, dataset, { ...query, offset, limit }, signal),
        { pageSize: PAGE_SIZE, signal: ctl.signal, onProgress: (done, total) => setProgress((p) => ({ ...p, [dataset]: `${done} / ${total} records` })) })
      setPrepared((p) => ({ ...p, [dataset]: result }))
    } catch (err) {
      if (isAbortError(err)) setFailures((f) => ({ ...f, [dataset]: 'Cancelled; nothing was exported.' }))
      else setFailures((f) => ({ ...f, [dataset]: err instanceof ExportIntegrityError ? `${err.code}: ${err.message}` : err instanceof Error ? err.message : String(err) }))
    } finally {
      setProgress((p) => ({ ...p, [dataset]: '' }))
      aborts.current.delete(dataset)
    }
  }

  const buildReport = async () => {
    if (!matchId || !overview) return
    setReportBusy(true)
    try {
      const [analytics, register] = await Promise.all([
        fetchMatchAnalytics(matchId, { jobId: jobId || null, proposalRunId: runId || null }),
        collectExport((offset, limit, signal) => fetchExportPage(matchId, 'canonical_identities', { jobId: jobId || null, proposalRunId: runId || null, offset, limit }, signal)),
      ])
      const job = videos?.jobs.find((j) => j.job_id === analytics.job_id)
      setReport(buildReportMarkdown({
        generatedAt: new Date().toISOString(),
        match: { match_id: matchId, name: (overview.match as any)?.name, match_date: (overview.match as any)?.match_date, venue: (overview.match as any)?.venue },
        sourceVideo: overview.source_video,
        analytics,
        workflow: overview.workflow as any,
        identities: register.records as any,
        videos: (job?.videos || []).map((v) => ({ mode: v.mode, render_id: v.render_id, status: outputStatus(v), duration_seconds: v.output?.duration_seconds })),
      }))
    } catch (err) {
      setReport(null)
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setReportBusy(false)
    }
  }

  const printReport = () => {
    if (!report) return
    const w = window.open('', '_blank', 'noopener=no')
    if (!w) return
    w.document.title = `SportsAlgo report ${matchId}`
    const pre = w.document.createElement('pre')
    pre.style.cssText = 'white-space:pre-wrap;font:12px/1.45 ui-monospace,Consolas,monospace;margin:24px'
    pre.textContent = report
    w.document.body.appendChild(pre)
    w.focus()
    w.print()
  }

  if (!matchId) return <EmptyState title="No match selected"><Link className="underline" to="/matches">Choose a match</Link></EmptyState>
  const job = videos?.jobs.find((j) => j.job_id === (jobId || overview?.selected_job_id))

  return (
    <div className="space-y-4">
      <header>
        <h1 className="text-xl font-bold text-white flex items-center gap-2"><FileDown className="w-5 h-5 text-rose-400" />Exports and reports</h1>
        <p className="text-xs text-slate-400">Structured exports with provenance (schema {catalog?.export_schema_version || '…'}). Every multi-page export is pinned to one source fingerprint and aborts if the data changes.</p>
      </header>
      {error && <ErrorState message={error} />}
      {!catalog ? (!error && <LoadingState label="Loading export catalogue…" />) : (
        <>
          <Panel title="Scope">
            <div className="flex flex-wrap items-end gap-3 text-xs">
              <label className="flex flex-col text-slate-400">CV job
                <select aria-label="Export job" value={jobId} onChange={(e) => setJobId(e.target.value)} className="mt-0.5 px-2 py-1 rounded bg-slate-950 border border-slate-700 text-white">
                  {(overview?.cv_jobs || []).filter((j) => j.tracklets_available).map((j) => <option key={j.job_id} value={j.job_id}>{j.job_id}</option>)}
                </select>
              </label>
              <label className="flex flex-col text-slate-400">Proposal run
                <select aria-label="Export proposal run" value={runId} onChange={(e) => setRunId(e.target.value)} className="mt-0.5 px-2 py-1 rounded bg-slate-950 border border-slate-700 text-white">
                  <option value="">Dashboard default</option>
                  {runs.map((r) => <option key={r.proposal_run_id} value={r.proposal_run_id}>{shortId(r.proposal_run_id)} · {r.mode} · {r.freshness?.status}{r.freshness?.status !== 'CURRENT' ? ' (historical)' : ''}</option>)}
                </select>
              </label>
              <fieldset className="flex flex-wrap gap-3 text-slate-300"><legend className="text-slate-400">Records</legend>
                <label className="flex items-center gap-1"><input type="radio" name="sel" checked={selection === 'ALL'} onChange={() => setSelection('ALL')} />All available</label>
                <label className="flex items-center gap-1"><input type="radio" name="sel" checked={selection === 'PLAYERS'} onChange={() => setSelection('PLAYERS')} disabled={!identities.length} />Selected players</label>
                <label className="flex items-center gap-1"><input type="radio" name="sel" checked={selection === 'INTERVAL'} onChange={() => setSelection('INTERVAL')} />Time interval</label>
              </fieldset>
              {selection === 'PLAYERS' && (
                <select multiple aria-label="Players to export" value={players} onChange={(e) => setPlayers([...e.target.selectedOptions].map((o) => o.value))}
                  className="px-2 py-1 rounded bg-slate-950 border border-slate-700 text-white min-w-[10rem]">
                  {identities.map((i) => <option key={i.id} value={i.id}>{i.label}</option>)}
                </select>
              )}
              {selection === 'INTERVAL' && (
                <span className="flex items-end gap-1">
                  <label className="flex flex-col text-slate-400">From (s)<input aria-label="Interval start seconds" type="number" min={0} step="0.1" value={start} onChange={(e) => setStart(e.target.value)} className="mt-0.5 w-24 px-2 py-1 rounded bg-slate-950 border border-slate-700 text-white" /></label>
                  <label className="flex flex-col text-slate-400">To (s)<input aria-label="Interval end seconds" type="number" min={0} step="0.1" value={end} onChange={(e) => setEnd(e.target.value)} className="mt-0.5 w-24 px-2 py-1 rounded bg-slate-950 border border-slate-700 text-white" /></label>
                </span>
              )}
            </div>
            <p className="text-[11px] text-slate-500 mt-2">Player and interval filters apply to the canonical register and appearance intervals; other datasets always export all records of the selected job and run (stated in each file's metadata).</p>
          </Panel>

          <Panel title="Datasets">
            <ul className="divide-y divide-slate-800" data-testid="export-datasets">
              {catalog.datasets.map((d) => {
                const res = prepared[d.dataset]
                return (
                  <li key={d.dataset} className="py-2 text-xs space-y-1" data-dataset={d.dataset}>
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-semibold text-slate-200">{d.dataset.replace(/_/g, ' ')}</span>
                      <span className="text-slate-500">{d.description}</span>
                      <span className="ml-auto flex flex-wrap gap-1">
                        {progress[d.dataset] ? (<>
                          <span className="text-slate-400">{progress[d.dataset]}</span>
                          <button type="button" className={buttonCls.ghost} onClick={() => aborts.current.get(d.dataset)?.abort()}>Cancel</button>
                        </>) : <button type="button" className={buttonCls.secondary} onClick={() => prepare(d.dataset)}>Prepare</button>}
                      </span>
                    </div>
                    {failures[d.dataset] && <Notice tone="error">{failures[d.dataset]}</Notice>}
                    {res && (
                      <div className="rounded border border-slate-800 p-2 space-y-1" data-testid={`prepared-${d.dataset}`}>
                        <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-300">
                          <Tone tone="emerald">{res.records.length} records</Tone>
                          <span>{selectionText(res.meta)}</span>
                          <span className="text-slate-500">{res.pages} page(s) · fingerprint <IdCode id={res.meta.provenance.source_fingerprint} keep={12} /> · revision <IdCode id={res.meta.scope.canonical_revision} /> · run <IdCode id={res.meta.scope.proposal_run_id} /></span>
                        </div>
                        <div className="flex flex-wrap gap-1">
                          {d.formats.includes('csv') && <button type="button" className={buttonCls.ghost} onClick={() => downloadText(exportFilename(d.dataset, res.meta, 'csv'), exportCsv(res), 'text/csv')}>Download CSV</button>}
                          {d.formats.includes('csv') && <button type="button" className={buttonCls.ghost} onClick={() => downloadText(exportFilename(d.dataset, res.meta, 'json').replace(/\.json$/, '.metadata.json'), JSON.stringify(exportMetadata(d.dataset, res), null, 2), 'application/json')}>CSV metadata (JSON)</button>}
                          {d.formats.includes('json') && <button type="button" className={buttonCls.ghost} onClick={() => downloadText(exportFilename(d.dataset, res.meta, 'json'), exportJson(d.dataset, res), 'application/json')}>Download JSON</button>}
                        </div>
                      </div>
                    )}
                  </li>
                )
              })}
            </ul>
          </Panel>

          <Panel title="Registered annotated videos" subtitle="Downloads stream existing registered files; nothing is rendered for a download.">
            {!job?.videos.length ? <p className="text-[11px] text-slate-500">No registered outputs for this job.</p> : (
              <ul className="space-y-1 text-[11px]">
                {job.videos.map((v) => (
                  <li key={v.render_id} className="flex flex-wrap items-center gap-2 text-slate-300">
                    <Tone tone="slate">{v.mode}</Tone><IdCode id={v.render_id} /><Tone tone={outputStatus(v) === 'CURRENT' ? 'emerald' : outputStatus(v) === 'STALE' ? 'amber' : 'slate'}>{outputStatus(v).toLowerCase()}</Tone>
                    {v.integrity_status === 'VERIFIED' ? <a className="underline" href={videoDownloadUrl(v.download_url)} download>Download MP4</a> : <span className="text-rose-300">not downloadable ({v.integrity_status})</span>}
                  </li>
                ))}
              </ul>
            )}
          </Panel>

          <Panel title="Match analysis report" subtitle="Markdown built only from system data; implemented, experimental, measured and unmeasured items are labelled."
            actions={<span className="flex gap-1">
              <button type="button" className={buttonCls.secondary} onClick={buildReport} disabled={reportBusy || !overview}><FileText className="w-3.5 h-3.5" />{reportBusy ? 'Building…' : 'Build report'}</button>
              {report && <button type="button" className={buttonCls.ghost} onClick={() => downloadText(`sportsalgo_${matchId}_${jobId || 'job'}_report_${new Date().toISOString().replace(/[-:]/g, '').slice(0, 15)}.md`, report, 'text/markdown')}>Download Markdown</button>}
              {report && <button type="button" className={buttonCls.ghost} onClick={printReport}><Printer className="w-3.5 h-3.5" />Print</button>}
            </span>}>
            {report ? <pre className="text-[11px] whitespace-pre-wrap text-slate-300 max-h-[60vh] overflow-auto" data-testid="report-preview">{report}</pre>
              : <p className="text-[11px] text-slate-500">Build the report to preview it.</p>}
          </Panel>
        </>
      )}
    </div>
  )
}

export default ExportsPage

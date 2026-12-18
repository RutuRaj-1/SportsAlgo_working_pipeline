// Phase 9A/9B: canonical player identities (authoritative, human-reviewed). P-numbers come from the backend only.
// 9B adds the identity register (pinned export of every identity with documented metrics), an interactive appearance
// timeline linked to the source video, and links to the tracklet inspector and the comparison player.
import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom'
import { Fingerprint, GitMerge, PlayCircle, Scissors, ShieldCheck, Undo2, UserCheck } from 'lucide-react'
import {
  ApiError,
  fetchCanonicalIdentities,
  fetchCanonicalIdentityTimeline,
  fetchExportPage,
  fetchIdentityProjectionStatus,
  fetchMatch,
  fetchRoster,
  newIdempotencyKey,
  recoverIdentityProjections,
  submitIdentityEvent,
  validateIdentityEvent,
} from '../services/api'
import type { CanonicalIdentityListResponse, CanonicalIdentityTimeline, Match, RosterManifest } from '../types'
import { useMatchStore } from '../store/useMatchStore'
import { canonicalLabel, CANONICAL_STATE_INFO, formatGapSeconds, formatMediaSeconds, isRosterVerified, trackletLabel } from '../lib/identityLabels'
import { listState, LIST_STATE_MESSAGES } from '../lib/overviewModel'
import { appearanceSeekTargets, gapSeekTargets, isVerifiedClock } from '../lib/videoModes'
import { prepareAssignRoster, prepareMerge, prepareRevoke, prepareSplit, preparedIsCurrent, type PreparedIdentityOp } from '../lib/identityOps'
import { reviewerNameProblem } from '../lib/reviewerName'
import { createRequestGuard } from '../lib/poller'
import {
  buttonCls, CanonicalChip, Dialog, EmptyState, ErrorState, IdCode, LoadingState, Notice, Panel, ReviewerNameField, Tone, TrackletChip,
} from '../components/common/ui'
import { CropViewer, EvidenceStrip, MatchVideoPlayer, type VideoHandle } from '../components/media/Media'
import { AppearanceTimeline } from '../components/timeline/AppearanceTimeline'
import { buildLanes, gapMarkers } from '../lib/timelineModel'
import { collectExport, type CollectedExport } from '../lib/exportModel'
import { isAbortError } from '../lib/loading'
import { cn, formatDurationSeconds } from '../lib/utils'

const PAGE = 50
const STATE_FILTERS = ['', 'PROVISIONAL', 'VERIFIED', 'AMBIGUOUS', 'RETIRED,SUPERSEDED']

export const IdentitiesPage: React.FC = () => {
  const { matchId: routeMatchId } = useParams<{ matchId: string }>()
  const { activeMatchId, setActiveMatch } = useMatchStore()
  const matchId = routeMatchId || activeMatchId
  const [params, setParams] = useSearchParams()
  const selectedCid = params.get('identity')
  const [match, setMatch] = useState<Match | null>(null)
  const [roster, setRoster] = useState<RosterManifest | null>(null)
  const [list, setList] = useState<CanonicalIdentityListResponse | null>(null)
  const [listError, setListError] = useState<string | null>(null)
  const [stateFilter, setStateFilter] = useState('')
  const [offset, setOffset] = useState(0)
  const [timeline, setTimeline] = useState<CanonicalIdentityTimeline | null>(null)
  const [timelineError, setTimelineError] = useState<string | null>(null)
  const [projection, setProjection] = useState<Record<string, any> | null>(null)
  const [reviewer, setReviewer] = useState('')
  const [refresh, setRefresh] = useState(0)
  const [op, setOp] = useState<PreparedIdentityOp | null>(null)
  const [opPreview, setOpPreview] = useState<Record<string, any> | null>(null)
  const [opError, setOpError] = useState<string | null>(null)
  const [opBusy, setOpBusy] = useState(false)
  const [notice, setNotice] = useState<{ tone: 'success' | 'warning' | 'error'; text: string } | null>(null)
  const [dialog, setDialog] = useState<null | 'roster' | 'merge' | 'split' | 'revoke' | 'recover'>(null)
  const [rosterPick, setRosterPick] = useState('')
  const [mergePick, setMergePick] = useState('')
  const [splitPick, setSplitPick] = useState<string[]>([])
  const [revokePick, setRevokePick] = useState('')
  const [crops, setCrops] = useState<Array<{ src: string; caption: string }>>([])
  const video = useRef<VideoHandle>(null)
  const navigate = useNavigate()
  const [playhead, setPlayhead] = useState<number | null>(null)
  const [register, setRegister] = useState<CollectedExport | null>(null)
  const [registerError, setRegisterError] = useState<string | null>(null)
  const [sortKey, setSortKey] = useState<string>('display_player_number')
  const guard = useRef(createRequestGuard())

  useEffect(() => {
    if (!matchId) return
    fetchMatch(matchId).then((m) => { setMatch(m); setActiveMatch(m) }).catch(() => undefined)
    fetchRoster(matchId).then(setRoster).catch(() => setRoster(null))
  }, [matchId])

  useEffect(() => {
    if (!matchId) return
    const token = guard.current.begin(`${matchId}|${stateFilter}|${offset}|${refresh}`)
    setListError(null)
    fetchCanonicalIdentities(matchId, { state: stateFilter || undefined, limit: PAGE, offset })
      .then((res) => { if (guard.current.isCurrent(token)) setList(res) })
      .catch((err) => { if (guard.current.isCurrent(token)) setListError(err instanceof Error ? err.message : String(err)) })
    fetchIdentityProjectionStatus(matchId).then(setProjection).catch(() => setProjection(null))
  }, [matchId, stateFilter, offset, refresh])

  // Identity register: every identity with backend-computed metrics, collected from the revision-pinned export.
  useEffect(() => {
    if (!matchId) return
    const ctl = new AbortController()
    setRegisterError(null)
    collectExport((offset, limit, signal) => fetchExportPage(matchId, 'canonical_identities', { offset, limit }, signal), { signal: ctl.signal, pageSize: 500 })
      .then(setRegister)
      .catch((err) => { if (!isAbortError(err)) setRegisterError(err instanceof Error ? err.message : String(err)) })
    return () => ctl.abort()
  }, [matchId, refresh])

  useEffect(() => {
    setTimeline(null)
    setTimelineError(null)
    if (!matchId || !selectedCid) return
    let alive = true
    fetchCanonicalIdentityTimeline(matchId, selectedCid)
      .then((t) => { if (alive) setTimeline(t) })
      .catch((err) => { if (alive) setTimelineError(err instanceof Error ? err.message : String(err)) })
    return () => { alive = false }
  }, [matchId, selectedCid, refresh])

  const revision = list?.projection?.revision ?? null
  const identity = timeline?.identity ?? null
  const jobId = timeline?.appearances?.[0]?.job_id ?? null
  const players = useMemo(() => (roster?.players || []).filter((p) => p.status === 'active'), [roster])
  const reviewerProblem = reviewerNameProblem(reviewer)
  const clockVerified = timeline?.media_clock ? Boolean(timeline.media_clock.verified && isVerifiedClock(timeline.media_clock.status)) : undefined

  const state = list ? listState({ initialised: Boolean(list.projection?.initialized) || list.total > 0 || list.unresolved_tracklets > 0,
    total: list.total, filterActive: Boolean(stateFilter) }) : null

  const select = (cid: string) => setParams((p) => { const n = new URLSearchParams(p); n.set('identity', cid); return n }, { replace: false })

  const prepare = async (prepared: PreparedIdentityOp) => {
    setOp(prepared)
    setOpPreview(null)
    setOpError(null)
    setOpBusy(true)
    try {
      setOpPreview(await validateIdentityEvent(matchId as string, prepared.payload))   // dry run, nothing written
    } catch (err) {
      setOpError(err instanceof ApiError ? `${err.code || err.status}: ${err.message}` : String(err))
    } finally {
      setOpBusy(false)
    }
  }

  const commitOp = async () => {
    if (!op || !matchId) return
    setOpBusy(true)
    try {
      const res = await submitIdentityEvent(matchId, op.payload)   // same key and revision as the preview
      setNotice({ tone: res.outcome === 'COMMITTED_PROJECTION_RECOVERY_REQUIRED' ? 'warning' : 'success',
        text: `${op.kind} ${res.commit_status}${res.outcome === 'COMMITTED_PROJECTION_RECOVERY_REQUIRED' ? ' — projections need recovery' : ''}.` })
      setOp(null)
      setOpPreview(null)
      setDialog(null)
      setRefresh((r) => r + 1)
    } catch (err) {
      const network = !(err instanceof ApiError)
      setOpError(network ? 'Network error: the outcome is unknown. Press Commit again to resend the identical request (idempotent).'
        : `${(err as ApiError).code || (err as ApiError).status}: ${(err as Error).message} — nothing was committed.`)
      if (!network && (err as ApiError).code === 'STALE_CANONICAL_REVISION') { setOp(null); setOpPreview(null); setRefresh((r) => r + 1) }
    } finally {
      setOpBusy(false)
    }
  }

  const closeDialog = () => { setDialog(null); setOp(null); setOpPreview(null); setOpError(null) }

  if (!matchId) return <EmptyState title="No match selected"><Link className="underline" to="/matches">Choose a match</Link></EmptyState>

  return (
    <div className="space-y-4">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white flex items-center gap-2"><Fingerprint className="w-5 h-5 text-rose-400" />Canonical player identities</h1>
          <p className="text-xs text-slate-400">{match?.name || matchId} · persistent IDs created only by explicit human decisions · revision <IdCode id={revision} /></p>
        </div>
        <div className="flex items-center gap-2 text-xs">
          {projection && <Tone tone={projection.status === 'CONSISTENT' ? 'emerald' : 'amber'}>projections {projection.status}</Tone>}
          {projection && projection.status !== 'CONSISTENT' && <button type="button" className={buttonCls.secondary} onClick={() => setDialog('recover')}>Recover…</button>}
        </div>
      </header>
      {notice && <Notice tone={notice.tone}>{notice.text}</Notice>}

      <Panel title="Identity register" subtitle={register ? <>{register.records.length} active identities · revision <IdCode id={register.meta.scope.canonical_revision} /> · observed (camera-visible) time is not playing time</> : undefined}>
        {registerError ? <ErrorState message={registerError} /> : !register ? <LoadingState label="Loading identity register…" /> : register.records.length === 0
          ? <p className="text-[11px] text-slate-500">No canonical identities yet. Machine proposals are never listed here.</p> : (
          <div className="overflow-x-auto">
            <table className="w-full text-[11px]" data-testid="identity-register">
              <thead>
                <tr className="text-left text-slate-500">
                  {([['display_player_number', 'Player'], ['state', 'Lifecycle'], ['roster_player_name', 'Roster'], ['member_tracklet_count', 'Tracklets'],
                    ['genuine_observation_count', 'Genuine obs.'], ['first_genuine_seconds', 'First'], ['last_genuine_seconds', 'Last'],
                    ['appearance_interval_count', 'Intervals'], ['observed_visible_seconds', 'Observed visible'], ['longest_unobserved_gap_seconds', 'Longest not-observed gap'],
                    ['supporting_event_count', 'Decisions'], ['conflict_types', 'Warnings']] as const).map(([k, label]) => (
                    <th key={k} className="font-normal py-1 pr-2 whitespace-nowrap">
                      <button type="button" className={cn('underline-offset-2 hover:underline', sortKey === k && 'text-slate-200 underline')} onClick={() => setSortKey(k)} aria-pressed={sortKey === k}>{label}</button>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {[...register.records].sort((a: any, b: any) => {
                  const x = a[sortKey], y = b[sortKey]
                  if (typeof x === 'number' && typeof y === 'number') return sortKey === 'display_player_number' ? x - y : y - x
                  return String(x ?? '').localeCompare(String(y ?? ''))
                }).map((r: any) => (
                  <tr key={r.canonical_identity_id} className={cn('border-t border-slate-800 cursor-pointer hover:bg-slate-900', r.canonical_identity_id === selectedCid && 'bg-rose-950/20')}
                    onClick={() => select(r.canonical_identity_id)}>
                    <td className="py-1 pr-2"><button type="button" className="font-semibold text-white" onClick={() => select(r.canonical_identity_id)}>{r.display_label}</button></td>
                    <td className="pr-2">{r.state}{r.roster_verified ? ' · roster-verified' : ''}</td>
                    <td className="pr-2">{r.roster_player_name ? `${r.roster_player_name}${r.roster_jersey_number ? ` #${r.roster_jersey_number}` : ''}` : <span className="text-slate-500">anonymous</span>}</td>
                    <td className="pr-2 tabular-nums">{r.member_tracklet_count}</td>
                    <td className="pr-2 tabular-nums">{r.genuine_observation_count}</td>
                    <td className="pr-2 tabular-nums">{formatMediaSeconds(r.first_genuine_seconds)}</td>
                    <td className="pr-2 tabular-nums">{formatMediaSeconds(r.last_genuine_seconds)}</td>
                    <td className="pr-2 tabular-nums">{r.appearance_interval_count ?? '—'}</td>
                    <td className="pr-2 tabular-nums">{formatDurationSeconds(r.observed_visible_seconds ?? null)}</td>
                    <td className="pr-2 tabular-nums">{formatGapSeconds(r.longest_unobserved_gap_seconds)}</td>
                    <td className="pr-2 tabular-nums">{r.supporting_event_count}</td>
                    <td className="pr-2">{r.conflict_types || (r.warning_count ? `${r.warning_count} warnings` : '—')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="text-[10px] text-slate-500 mt-1">Definitions: genuine observations exclude synthetic/interpolated rows; intervals are maximal runs of consecutive genuine frames; observed visible = union of genuine intervals on the media clock; a not-observed gap is not a confirmed exit. Sorting never changes player numbers.</p>
          </div>
        )}
      </Panel>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <Panel className="lg:col-span-4" title="Identities" subtitle={list ? `${list.total} shown by filter · ${list.unresolved_tracklets} tracklets unresolved` : undefined}
          actions={<select aria-label="Identity state filter" value={stateFilter} onChange={(e) => { setStateFilter(e.target.value); setOffset(0) }}
            className="px-2 py-1 rounded bg-slate-950 border border-slate-700 text-[11px] text-white">
            {STATE_FILTERS.map((s) => <option key={s} value={s}>{s ? s.replace(',', ' / ').toLowerCase() : 'active (all states)'}</option>)}
          </select>}>
          {listError ? <ErrorState message={listError} onRetry={() => setRefresh((r) => r + 1)} /> : !list ? <LoadingState label="Loading identities…" /> : state !== 'ROWS' ? (
            <EmptyState title={state === 'UNINITIALISED' ? 'Identity system not initialised' : state === 'FILTERED_EMPTY' ? 'No matching identities' : 'No identities yet'}>
              {LIST_STATE_MESSAGES[state as Exclude<typeof state, 'ROWS' | null>]}{' '}
              {state === 'EMPTY' && <Link className="underline" to={`/matches/${matchId}/review`}>Open Human Review</Link>}
            </EmptyState>
          ) : (
            <>
              <ul className="space-y-1">
                {list.identities.map((row) => (
                  <li key={row.canonical_identity_id}>
                    <button type="button" onClick={() => select(row.canonical_identity_id)} aria-current={row.canonical_identity_id === selectedCid}
                      className={cn('w-full text-left rounded-md border px-2 py-1.5 text-xs focus:outline-none focus-visible:ring-2 focus-visible:ring-rose-400',
                        row.canonical_identity_id === selectedCid ? 'border-rose-600 bg-rose-950/20' : 'border-slate-800 hover:border-slate-600')}>
                      <div className="flex items-center justify-between gap-2">
                        <CanonicalChip number={row.display_player_number} state={row.state} cid={row.canonical_identity_id} />
                        <span className="text-[11px] text-slate-400">{(row as any).member_count ?? row.members?.length ?? 0} tracklets</span>
                      </div>
                      <div className="text-[11px] text-slate-500 mt-0.5"><IdCode id={row.canonical_identity_id} keep={12} />
                        {(row as any).roster_binding?.player_name ? ` · ${(row as any).roster_binding.player_name}` : ''}</div>
                    </button>
                  </li>
                ))}
              </ul>
              <div className="flex items-center justify-between text-[11px] text-slate-400 mt-2">
                <span>{offset + 1}–{Math.min(offset + PAGE, list.total)} of {list.total}</span>
                <span className="flex gap-1">
                  <button type="button" className={buttonCls.ghost} disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>Previous</button>
                  <button type="button" className={buttonCls.ghost} disabled={offset + PAGE >= list.total} onClick={() => setOffset(offset + PAGE)}>Next</button>
                </span>
              </div>
            </>
          )}
        </Panel>

        <section className="lg:col-span-8 space-y-3" aria-label="Identity detail">
          {!selectedCid ? <Panel><EmptyState title="Select an identity">Its timeline, evidence and supporting decisions appear here.</EmptyState></Panel>
            : timelineError ? <ErrorState message={timelineError} />
              : !timeline ? <Panel><LoadingState label="Loading identity timeline…" /></Panel>
                : !identity ? (
                  <Notice tone="warning">This identity is {String((timeline as any).allocation_status)} (number never reused).
                    {timeline.resolved_canonical_identity_id && <> It resolves to <button type="button" className="underline" onClick={() => select(timeline.resolved_canonical_identity_id as string)}>its survivor</button>.</>}</Notice>
                ) : (
                  <>
                    <Panel
                      title={<span className="flex flex-wrap items-center gap-2"><CanonicalChip number={identity.display_player_number} state={identity.state} cid={identity.canonical_identity_id} />
                        <span className="text-[11px] font-normal text-slate-400">{CANONICAL_STATE_INFO[identity.state as keyof typeof CANONICAL_STATE_INFO]?.label}</span></span>}
                      subtitle={<><IdCode id={identity.canonical_identity_id} keep={24} />{timeline.alias_chain.length > 1 && <> · requested alias resolved through {timeline.alias_chain.length - 1} merge(s)</>}</>}
                      actions={<span className="flex flex-wrap gap-1">
                        <button type="button" className={buttonCls.secondary} disabled={!players.length} onClick={() => { setRosterPick(players[0]?.player_id || ''); setDialog('roster') }} title={players.length ? '' : 'Empty roster: identities stay anonymous'}>
                          <UserCheck className="w-3.5 h-3.5" />Bind roster player</button>
                        <button type="button" className={buttonCls.secondary} onClick={() => { setMergePick(''); setDialog('merge') }}><GitMerge className="w-3.5 h-3.5" />Merge</button>
                        <button type="button" className={buttonCls.secondary} disabled={identity.member_count < 2} onClick={() => { setSplitPick([]); setDialog('split') }}><Scissors className="w-3.5 h-3.5" />Split</button>
                        <button type="button" className={buttonCls.secondary} onClick={() => { setRevokePick(''); setDialog('revoke') }}><Undo2 className="w-3.5 h-3.5" />Revoke</button>
                        <Link className={buttonCls.secondary} to={`/matches/${matchId}/review?job=${jobId || ''}`}>Link more tracklets</Link>
                        <Link className={buttonCls.secondary} to={`/matches/${matchId}/videos?job=${jobId || ''}&identity=${identity.canonical_identity_id}`}>Compare videos</Link>
                      </span>}
                    >
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
                        <div><div className="text-slate-500 text-[11px]">Roster</div>{isRosterVerified(identity) && identity.roster_binding
                          ? <span className="text-emerald-300 flex items-center gap-1"><ShieldCheck className="w-3.5 h-3.5" />{identity.roster_binding.player_name}{identity.roster_binding.jersey_number ? ` #${identity.roster_binding.jersey_number}` : ''}</span>
                          : <span className="text-slate-400">Not roster-verified (anonymous)</span>}</div>
                        <div><div className="text-slate-500 text-[11px]">First seen</div>{formatMediaSeconds(timeline.first_genuine_observation?.first_genuine_seconds as number)}</div>
                        <div><div className="text-slate-500 text-[11px]">Last seen</div>{formatMediaSeconds(timeline.last_genuine_observation?.last_genuine_seconds as number)}</div>
                        <div><div className="text-slate-500 text-[11px]">Appearances / reappearances</div>{timeline.metrics?.tracklet_appearance_count} / {timeline.metrics?.reappearance_count}</div>
                        <div><div className="text-slate-500 text-[11px]">Visible (camera, genuine)</div>{formatDurationSeconds(timeline.metrics?.genuine_visible_seconds ?? null)}</div>
                        <div><div className="text-slate-500 text-[11px]">Genuine observations</div>{timeline.metrics?.genuine_observation_count}</div>
                        <div><div className="text-slate-500 text-[11px]">Longest unobserved gap</div>{formatGapSeconds(timeline.metrics?.longest_unobserved_gap_seconds)}</div>
                        <div><div className="text-slate-500 text-[11px]">Media clock</div>{timeline.media_clock?.status || '—'}</div>
                      </div>
                      {identity.conflicts.length > 0 && <Notice tone="warning">Conflicts (never auto-resolved): {identity.conflicts.map((c) => String(c.type)).join(', ')}</Notice>}
                      <p className="text-[11px] text-slate-500 mt-2">Visible duration is camera-visible time, not playing time. Distance, speed and pitch position are unavailable (no camera calibration).</p>
                    </Panel>

                    <Panel title="Appearance timeline and source video" subtitle="Click the timeline to seek; drag to select a range.">
                      <AppearanceTimeline lanes={buildLanes(timeline.appearances || [])} gaps={gapMarkers(timeline.gaps || [])} clockVerified={clockVerified !== false}
                        currentTime={playhead} onSeek={(t) => video.current?.seek(t)}
                        onLaneClick={(trk) => navigate(`/matches/${matchId}/inspect?job=${jobId || ''}&tracklet=${trk}`)} />
                      <div className="mt-2"><MatchVideoPlayer ref={video} matchId={matchId} clockVerified={clockVerified} onTime={setPlayhead} /></div>
                    </Panel>

                    <Panel title="Appearances" subtitle="Member tracklets in chronological order with verified media-clock times.">
                      <ol className="space-y-2">
                        {(timeline.appearances || []).map((a) => {
                          const gap = timeline.gaps?.find((g) => g.to_tracklet_id === a.tracklet_id)
                          return (
                            <li key={a.tracklet_id} className="space-y-1.5">
                              {gap && <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-400 pl-3 ml-2 border-l-2 border-dashed border-slate-700">
                                gap {formatGapSeconds(gap.genuine_gap_seconds)} · {gap.gap_kind === 'NOT_OBSERVED' ? 'not observed (not a confirmed exit)' : gap.gap_kind.toLowerCase()}
                                {(() => { const t = gapSeekTargets(gap, clockVerified !== false); return <>
                                  {t.before && <button type="button" className={buttonCls.ghost} onClick={() => video.current?.seek(t.before!.seconds)}>▶ before</button>}
                                  {t.after && <button type="button" className={buttonCls.ghost} onClick={() => video.current?.seek(t.after!.seconds)}>▶ after</button>}
                                </> })()}
                              </div>}
                              <div className="rounded-lg border border-slate-700 bg-slate-950/40 p-2.5 space-y-1.5">
                                <div className="flex flex-wrap items-center gap-2 text-xs"><TrackletChip id={a.tracklet_id} />
                                  <Link className="text-[11px] underline text-slate-400" to={`/matches/${matchId}/inspect?job=${a.job_id}&tracklet=${a.tracklet_id}`}>inspect</Link>
                                  <span className="text-[11px] text-slate-400">{formatMediaSeconds(a.first_genuine_seconds)}–{formatMediaSeconds(a.last_genuine_seconds)} · {a.genuine_observation_count} genuine · {a.full_extent.synthetic_row_count} synthetic (excluded)</span></div>
                                <EvidenceStrip evidence={a.representative_evidence} label={trackletLabel(a.tracklet_id)} onEnlarge={(src, caption) => setCrops((c) => [...c, { src, caption }].slice(-4))} />
                                <div className="flex flex-wrap gap-1">{appearanceSeekTargets(a, clockVerified !== false).map((t) => (
                                  <button key={t.label} type="button" className={buttonCls.ghost} onClick={() => video.current?.seek(t.seconds)}><PlayCircle className="w-3 h-3" />{t.label}</button>
                                ))}</div>
                              </div>
                            </li>
                          )
                        })}
                      </ol>
                    </Panel>

                    <Panel title="Supporting human decisions" subtitle="Append-only history; revoking withdraws an effect but keeps the record.">
                      <ul className="space-y-1 text-[11px]">
                        {(timeline.supporting_events || []).map((e: any) => (
                          <li key={e.event_id} className="flex flex-wrap items-center gap-2 text-slate-300">
                            <Tone tone="slate">{e.event_type}</Tone>{e.subject_tracklet_id && <TrackletChip id={e.subject_tracklet_id} />}
                            {e.object_tracklet_id && <><span className="text-slate-500">↔</span><TrackletChip id={e.object_tracklet_id} /></>}
                            <span className="text-slate-500">by {e.reviewer} · {e.timestamp}</span><IdCode id={e.event_id} />
                          </li>
                        ))}
                      </ul>
                    </Panel>
                  </>
                )}
        </section>
      </div>

      {/* Operation dialogs: prepare (one key + revision) -> dry-run validation -> explicit commit of the same payload */}
      <Dialog open={dialog !== null && dialog !== 'recover' && Boolean(identity)} wide onClose={closeDialog}
        title={dialog === 'roster' ? 'Bind a roster player' : dialog === 'merge' ? 'Merge identities' : dialog === 'split' ? 'Split identity' : 'Revoke a decision'}
        footer={<>
          <button type="button" className={buttonCls.secondary} onClick={closeDialog}>Cancel</button>
          <button type="button" className={buttonCls.secondary} disabled={opBusy || Boolean(reviewerProblem) || !revision || !identity || !jobId
            || (dialog === 'roster' && !rosterPick) || (dialog === 'merge' && !mergePick) || (dialog === 'split' && !splitPick.length) || (dialog === 'revoke' && !revokePick)}
            onClick={() => {
              if (!identity || !revision || !jobId) return
              const common = { jobId, reviewer, expectedRevision: revision, key: newIdempotencyKey('ide') }
              if (dialog === 'roster') {
                const p = players.find((x) => x.player_id === rosterPick)
                void prepare(prepareAssignRoster({ ...common, canonicalIdentityId: identity.canonical_identity_id, displayNumber: identity.display_player_number, rosterPlayerId: rosterPick, playerName: p?.player_name || rosterPick }))
              } else if (dialog === 'merge') {
                const other = list?.identities.find((x) => x.canonical_identity_id === mergePick)
                void prepare(prepareMerge({ ...common, canonicalIdentityId: identity.canonical_identity_id, otherCanonicalIdentityId: mergePick, numbers: [identity.display_player_number, other?.display_player_number ?? 0] }))
              } else if (dialog === 'split') {
                void prepare(prepareSplit({ ...common, canonicalIdentityId: identity.canonical_identity_id, displayNumber: identity.display_player_number, departingTrackletIds: splitPick }))
              } else if (dialog === 'revoke') {
                const ev: any = (timeline?.supporting_events || []).find((e: any) => e.event_id === revokePick)
                void prepare(prepareRevoke({ ...common, eventId: revokePick, eventType: ev?.event_type || 'event', subjectTrackletId: ev?.subject_tracklet_id }))
              }
            }}>Preview (dry run)</button>
          <button type="button" className={op?.destructive ? buttonCls.danger : buttonCls.primary}
            disabled={opBusy || !op || !opPreview?.valid || !preparedIsCurrent(op, revision) || Boolean(reviewerProblem)} onClick={commitOp}>
            Commit as {reviewer.trim() || '—'}
          </button>
        </>}>
        <ReviewerNameField value={reviewer} onChange={setReviewer} compact />
        {dialog === 'roster' && (
          <label className="block">Roster player
            <select value={rosterPick} onChange={(e) => { setRosterPick(e.target.value); setOp(null); setOpPreview(null) }} className="mt-1 w-full px-2 py-1 rounded bg-slate-950 border border-slate-700">
              {players.map((p) => <option key={p.player_id} value={p.player_id}>{p.player_name}{p.jersey_number ? ` #${p.jersey_number}` : ''}</option>)}
            </select>
          </label>
        )}
        {dialog === 'merge' && (
          <label className="block">Merge with
            <select value={mergePick} onChange={(e) => { setMergePick(e.target.value); setOp(null); setOpPreview(null) }} className="mt-1 w-full px-2 py-1 rounded bg-slate-950 border border-slate-700">
              <option value="">Choose an identity…</option>
              {(list?.identities || []).filter((x) => x.canonical_identity_id !== identity?.canonical_identity_id && x.state !== 'RETIRED' && x.state !== 'SUPERSEDED')
                .map((x) => <option key={x.canonical_identity_id} value={x.canonical_identity_id}>{canonicalLabel(x.display_player_number)} · {x.state}</option>)}
            </select>
          </label>
        )}
        {dialog === 'split' && identity && (
          <fieldset><legend className="mb-1">Departing tracklets (the remaining ones keep {canonicalLabel(identity.display_player_number)})</legend>
            <div className="flex flex-wrap gap-2">{(timeline?.appearances || []).map((a) => (
              <label key={a.tracklet_id} className="flex items-center gap-1"><input type="checkbox" checked={splitPick.includes(a.tracklet_id)}
                onChange={() => { setSplitPick((s) => s.includes(a.tracklet_id) ? s.filter((x) => x !== a.tracklet_id) : [...s, a.tracklet_id]); setOp(null); setOpPreview(null) }} />{trackletLabel(a.tracklet_id)}</label>
            ))}</div>
          </fieldset>
        )}
        {dialog === 'revoke' && (
          <label className="block">Decision to revoke
            <select value={revokePick} onChange={(e) => { setRevokePick(e.target.value); setOp(null); setOpPreview(null) }} className="mt-1 w-full px-2 py-1 rounded bg-slate-950 border border-slate-700">
              <option value="">Choose a decision…</option>
              {(timeline?.supporting_events || []).filter((e: any) => !['confirm', 'reject', 'manual_assign', 'reassign', 'mark_unknown', 'defer', 'revoke'].includes(e.event_type))
                .map((e: any) => <option key={e.event_id} value={e.event_id}>{e.event_type} · {e.subject_tracklet_id}{e.object_tracklet_id ? `↔${e.object_tracklet_id}` : ''} · {e.reviewer}</option>)}
            </select>
          </label>
        )}
        {op && <Notice tone={op.destructive ? 'warning' : 'info'}>{op.summary}</Notice>}
        {opBusy && <LoadingState label="Validating…" />}
        {opPreview && (
          <Notice tone={opPreview.valid ? 'success' : 'warning'}>Dry run: {opPreview.outcome}. Nothing has been written.
            {(opPreview.new_warnings || []).length > 0 && <div>Warnings: {(opPreview.new_warnings as any[]).map((w) => w.type).join(', ')}</div>}</Notice>
        )}
        {opError && <ErrorState message={opError} />}
      </Dialog>

      <Dialog open={dialog === 'recover'} title="Rebuild identity projections" onClose={closeDialog}
        footer={<>
          <button type="button" className={buttonCls.secondary} onClick={closeDialog}>Cancel</button>
          <button type="button" className={buttonCls.primary} disabled={Boolean(reviewerProblem) || opBusy} onClick={async () => {
            setOpBusy(true)
            try { const r = await recoverIdentityProjections(matchId, reviewer.trim()); setNotice({ tone: 'success', text: `Recovery: ${r?.status_after?.status}` }); closeDialog(); setRefresh((x) => x + 1) }
            catch (err) { setOpError((err as Error).message) } finally { setOpBusy(false) }
          }}>Rebuild</button>
        </>}>
        <ReviewerNameField value={reviewer} onChange={setReviewer} compact />
        <p>Rebuilds derived projections from the authoritative audit history. No decision is added, removed or changed.</p>
        {opError && <ErrorState message={opError} />}
      </Dialog>
      <CropViewer items={crops} onClose={() => setCrops([])} onRemove={(src) => setCrops((c) => c.filter((x) => x.src !== src))} />
    </div>
  )
}

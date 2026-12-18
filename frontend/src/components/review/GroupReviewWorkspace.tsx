// Phase 9A: group-level Human Review workspace (Phase 8C APIs).
// Left: proposal queue. Centre: the selected machine proposal (video, appearance timeline, verified evidence,
// selection). Right: relationships, plan, confirmation and review actions. Only the backend plan decides whether a
// group is valid; only an explicit, confirmed human submission writes authoritative events.
import React, { useCallback, useEffect, useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { AlertTriangle, CheckCircle2, ClipboardCheck, Link2, PlayCircle, RefreshCw, Split, XCircle } from 'lucide-react'
import {
  ApiError,
  fetchGroupReviewBatch,
  fetchGroupReviewQueue,
  fetchIdentityProjectionStatus,
  fetchProposalGroupTimeline,
  fetchProposalRuns,
  newIdempotencyKey,
  previewGroupReviewPlan,
  recordDifferentPerson,
  recordGroupReviewDisposition,
  recoverIdentityProjections,
  submitGroupReviewBatch,
  type ProposalRunRow,
} from '../../services/api'
import type {
  GroupReviewDispositionAction,
  GroupReviewPlan,
  GroupReviewQueue,
  ProposalGroupTimeline,
} from '../../types'
import {
  addHumanLink,
  buildPlanRequest,
  confirmGate,
  createPendingSubmission,
  describePlan,
  GATE_MESSAGES,
  interpretBatch,
  loadPending,
  newSelection,
  removeHumanLink,
  removePending,
  savePending,
  selectAll,
  selectedIds,
  selectionKey,
  toggleExclusion,
  type OutcomeView,
  type PendingSubmission,
  type ReviewSelection,
} from '../../lib/reviewSession'
import { browserStorage, reviewerNameProblem } from '../../lib/reviewerName'
import { createRequestGuard } from '../../lib/poller'
import { appearanceSeekTargets, gapSeekTargets, isVerifiedClock } from '../../lib/videoModes'
import { formatGapSeconds, formatMediaSeconds, formatScore, trackletLabel } from '../../lib/identityLabels'
import {
  buttonCls, CanonicalChip, Dialog, EmptyState, ErrorState, IdCode, LoadingState, MachineStatusBadge, Notice, Panel,
  ProposalChip, ReviewerNameField, ReviewStateBadge, Tone, TrackletChip,
} from '../common/ui'
import { CropViewer, EvidenceStrip, MatchVideoPlayer, type VideoHandle } from '../media/Media'
import { ReviewQueueList } from './ReviewQueueList'
import { cn } from '../../lib/utils'

interface Props {
  matchId: string
  jobId: string | null
  reviewer: string
  onReviewerChange: (v: string) => void
  onOpenPairReview?: () => void
  onCommitted?: () => void
}

type Busy = null | 'plan' | 'submit' | 'retry' | 'disposition' | 'different' | 'recover'

export const GroupReviewWorkspace: React.FC<Props> = ({ matchId, jobId, reviewer, onReviewerChange, onOpenPairReview, onCommitted }) => {
  const [params, setParams] = useSearchParams()
  const runId = params.get('run')
  const groupId = params.get('group')
  const [runs, setRuns] = useState<ProposalRunRow[]>([])
  const [runsError, setRunsError] = useState<string | null>(null)
  const [runsLoading, setRunsLoading] = useState(false)
  const [queue, setQueue] = useState<GroupReviewQueue | null>(null)
  const [queueError, setQueueError] = useState<string | null>(null)
  const [timeline, setTimeline] = useState<ProposalGroupTimeline | null>(null)
  const [timelineError, setTimelineError] = useState<string | null>(null)
  const [selection, setSelection] = useState<ReviewSelection | null>(null)
  const [plan, setPlan] = useState<GroupReviewPlan | null>(null)
  const [planKey, setPlanKey] = useState<string | null>(null)
  const [planError, setPlanError] = useState<string | null>(null)
  const [busy, setBusy] = useState<Busy>(null)
  const [outcome, setOutcome] = useState<(OutcomeView & { batchId?: string | null }) | null>(null)
  const [pending, setPending] = useState<PendingSubmission[]>([])
  const [confirmOpen, setConfirmOpen] = useState(false)
  const [notes, setNotes] = useState('')
  const [dispositionDialog, setDispositionDialog] = useState<null | { action: GroupReviewDispositionAction; tracklet?: string; relationship?: string; title: string; text: string }>(null)
  const [differentDialog, setDifferentDialog] = useState<null | { a: string; b: string; key: string; relationship?: string }>(null)
  const [linkDialog, setLinkDialog] = useState<null | { a: string; b: string }>(null)
  const [recoverOpen, setRecoverOpen] = useState(false)
  const [message, setMessage] = useState<{ tone: 'success' | 'warning' | 'error' | 'info'; text: string } | null>(null)
  const [crops, setCrops] = useState<Array<{ src: string; caption: string }>>([])
  const [refresh, setRefresh] = useState(0)
  const video = useRef<VideoHandle>(null)
  const guard = useRef(createRequestGuard())
  const storage = browserStorage()

  const setParam = useCallback((key: string, value: string | null) => {
    setParams((prev) => {
      const next = new URLSearchParams(prev)
      if (value) next.set(key, value)
      else next.delete(key)
      if (key === 'run') next.delete('group')
      return next
    }, { replace: true })
  }, [setParams])

  // Proposal runs for the job; default to the newest CURRENT unassisted run.
  useEffect(() => {
    if (!jobId) return
    let alive = true
    setRunsLoading(true)
    setRunsError(null)
    fetchProposalRuns(matchId, jobId)
      .then((res) => {
        if (!alive) return
        setRuns(res.runs)
        if (!runId || !res.runs.some((r) => r.proposal_run_id === runId)) {
          const current = res.runs.filter((r) => r.freshness?.status === 'CURRENT')
          const pick = [...current].reverse().find((r) => r.mode === 'UNASSISTED') ?? current[current.length - 1] ?? res.runs[res.runs.length - 1]
          if (pick) setParam('run', pick.proposal_run_id)
        }
      })
      .catch((err) => { if (alive) setRunsError(err instanceof Error ? err.message : String(err)) })
      .finally(() => { if (alive) setRunsLoading(false) })
    return () => { alive = false }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [matchId, jobId])

  useEffect(() => { setPending(loadPending(storage, matchId)) }, [matchId])

  // Review queue (complete, one response per run).
  useEffect(() => {
    if (!runId) return
    let alive = true
    setQueueError(null)
    fetchGroupReviewQueue(matchId, runId)
      .then((q) => { if (alive) setQueue(q) })
      .catch((err) => { if (alive) setQueueError(err instanceof Error ? err.message : String(err)) })
    return () => { alive = false }
  }, [matchId, runId, refresh])

  // A different group (or run) resets plan, outcome and messages; a data refresh after a decision keeps the
  // outcome visible (Phase 9A defect fix: the committed result used to be cleared by the post-commit refresh).
  const groupScope = `${runId || ''}|${groupId || ''}`
  useEffect(() => {
    setPlan(null)
    setPlanKey(null)
    setPlanError(null)
    setOutcome(null)
    setMessage(null)
  }, [groupScope])

  // Selected group timeline (reloaded on group change and after every decision).
  useEffect(() => {
    setTimelineError(null)
    if (!runId || !groupId) { setTimeline(null); setSelection(null); return }
    const token = guard.current.begin(`${matchId}|${runId}|${groupId}`)
    fetchProposalGroupTimeline(matchId, runId, groupId)
      .then((tl) => {
        if (!guard.current.isCurrent(token)) return
        setTimeline(tl)
        setSelection((prev) => prev && prev.proposalGroupId === tl.proposal_group_id && prev.proposalRunId === tl.proposal_run_id
          ? { ...prev, memberIds: tl.members.map((m) => m.tracklet_id) }
          : newSelection({
          matchId, jobId: tl.job_id, proposalRunId: tl.proposal_run_id, proposalGroupId: tl.proposal_group_id,
          memberIds: tl.members.map((m) => m.tracklet_id),
        }, tl.review_state?.excluded_tracklet_ids || []))
      })
      .catch((err) => { if (guard.current.isCurrent(token)) setTimelineError(err instanceof Error ? err.message : String(err)) })
  }, [matchId, runId, groupId, refresh])

  const currentKey = selection ? selectionKey(selection) : ''
  const gate = confirmGate({
    reviewer, plan, planSelectionKey: planKey, currentSelectionKey: currentKey, inFlight: busy !== null,
    hasUnresolvedPending: pending.some((p) => p.request.proposal_group_id === selection?.proposalGroupId),
  })
  const description = plan ? describePlan(plan) : null
  const clockVerified = timeline?.media_clock ? isVerifiedClock(timeline.media_clock.status) && timeline.media_clock.verified : undefined

  const generatePlan = async () => {
    if (!selection) return
    setBusy('plan')
    setPlanError(null)
    setOutcome(null)
    try {
      const key = selectionKey(selection)
      const res = await previewGroupReviewPlan(matchId, buildPlanRequest(selection))
      setPlan(res)
      setPlanKey(key)
    } catch (err) {
      setPlan(null)
      setPlanKey(null)
      setPlanError(err instanceof ApiError && err.code ? `${err.code}: ${err.message}` : err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(null)
    }
  }

  const applyBatchResult = (pendingSub: PendingSubmission, result: Awaited<ReturnType<typeof submitGroupReviewBatch>>) => {
    const view = interpretBatch(result)
    setOutcome({ ...view, batchId: result.batch_id })
    if (view.keepPending) {
      const updated = { ...pendingSub, lastStatus: result.batch_status, batchId: result.batch_id ?? pendingSub.batchId }
      savePending(storage, updated)
    } else {
      removePending(storage, pendingSub.request.idempotency_key)
    }
    setPending(loadPending(storage, matchId))
    if (view.invalidatePlan) { setPlan(null); setPlanKey(null) }
    if (view.refreshAuthoritativeState) { setRefresh((r) => r + 1); onCommitted?.() }
  }

  const submitConfirmed = async () => {
    if (!selection || !plan || gate.length) return
    // One idempotency key per confirmed plan; created once and persisted before the request is sent.
    const pendingSub = createPendingSubmission({ selection, plan, reviewer, notes, key: newIdempotencyKey('grb'), nowIso: new Date().toISOString() })
    savePending(storage, pendingSub)
    setPending(loadPending(storage, matchId))
    setConfirmOpen(false)
    setBusy('submit')
    try {
      applyBatchResult(pendingSub, await submitGroupReviewBatch(matchId, pendingSub.request))
    } catch (err) {
      const network = !(err instanceof ApiError)
      setOutcome({ tone: 'error', title: network ? 'Network error · outcome unknown' : `Refused (${(err as ApiError).code || (err as ApiError).status})`,
        message: network ? 'The request may or may not have reached the backend. Retry the exact same submission; it is idempotent.'
          : (err as Error).message,
        committedCount: 0, pendingCount: 0, nextAction: network ? 'RETRY_SAME_REQUEST' : 'ADJUST_SELECTION',
        keepPending: network, refreshAuthoritativeState: false, invalidatePlan: !network })
      if (!network) { removePending(storage, pendingSub.request.idempotency_key); setPending(loadPending(storage, matchId)) }
    } finally {
      setBusy(null)
    }
  }

  const retryExact = async (p: PendingSubmission) => {
    setBusy('retry')
    try {
      applyBatchResult(p, await submitGroupReviewBatch(matchId, p.request))   // identical body and key
    } catch (err) {
      const network = !(err instanceof ApiError)
      setOutcome({ tone: 'error', title: network ? 'Network error' : `Retry refused (${(err as ApiError).code || ''})`,
        message: (err as Error).message, committedCount: 0, pendingCount: 0, nextAction: network ? 'RETRY_SAME_REQUEST' : 'NONE',
        keepPending: network, refreshAuthoritativeState: false, invalidatePlan: false })
    } finally {
      setBusy(null)
    }
  }

  const checkPending = async (p: PendingSubmission) => {
    if (!p.batchId) return retryExact(p)
    setBusy('retry')
    try {
      const view = await fetchGroupReviewBatch(matchId, p.batchId)
      setOutcome({ ...interpretBatch(view), batchId: view.batch_id })
    } catch (err) {
      setMessage({ tone: 'error', text: (err as Error).message })
    } finally {
      setBusy(null)
    }
  }

  const discardPending = (p: PendingSubmission) => {
    removePending(storage, p.request.idempotency_key)
    setPending(loadPending(storage, matchId))
  }

  const recordDisposition = async () => {
    if (!dispositionDialog || !selection) return
    setBusy('disposition')
    try {
      await recordGroupReviewDisposition(matchId, {
        job_id: selection.jobId, proposal_run_id: selection.proposalRunId, proposal_group_id: selection.proposalGroupId,
        action: dispositionDialog.action, tracklet_id: dispositionDialog.tracklet, relationship_id: dispositionDialog.relationship,
        reviewer: reviewer.trim(), idempotency_key: newIdempotencyKey('rdp'), notes: notes.trim() || undefined,
      })
      setMessage({ tone: 'success', text: `${dispositionDialog.title} recorded (review state only; no identity event).` })
      setDispositionDialog(null)
      setRefresh((r) => r + 1)
    } catch (err) {
      setMessage({ tone: 'error', text: err instanceof ApiError ? `${err.code || err.status}: ${err.message}` : String(err) })
    } finally {
      setBusy(null)
    }
  }

  const submitDifferentPerson = async () => {
    if (!differentDialog || !selection) return
    setBusy('different')
    try {
      const status = await fetchIdentityProjectionStatus(matchId)
      const res = await recordDifferentPerson(matchId, {
        job_id: selection.jobId, tracklet_a: differentDialog.a, tracklet_b: differentDialog.b, reviewer: reviewer.trim(),
        idempotency_key: differentDialog.key, expected_canonical_revision: status?.canonical?.current_revision,
        proposal_run_id: selection.proposalRunId, proposal_group_id: selection.proposalGroupId,
        relationship_id: differentDialog.relationship, notes: notes.trim() || undefined,
      })
      setMessage({ tone: 'success', text: `DIFFERENT_PERSON recorded as an authoritative cannot-link event (${res.commit_status}).` })
      setDifferentDialog(null)
      setPlan(null)
      setPlanKey(null)
      setRefresh((r) => r + 1)
      onCommitted?.()
    } catch (err) {
      setMessage({ tone: 'error', text: err instanceof ApiError ? `${err.code || err.status}: ${err.message} — nothing was recorded.` : String(err) })
    } finally {
      setBusy(null)
    }
  }

  const runRecovery = async () => {
    setBusy('recover')
    try {
      const res = await recoverIdentityProjections(matchId, reviewer.trim())
      setMessage({ tone: res?.status_after?.status === 'CONSISTENT' ? 'success' : 'warning', text: `Projection recovery: ${res?.status_after?.status || 'done'}.` })
      setRecoverOpen(false)
      setRefresh((r) => r + 1)
    } catch (err) {
      setMessage({ tone: 'error', text: (err as Error).message })
    } finally {
      setBusy(null)
    }
  }

  const reviewerProblem = reviewerNameProblem(reviewer)
  const members = timeline?.members ?? []
  const stale = timeline?.effective_status === 'STALE'

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
      {/* LEFT */}
      <aside className="lg:col-span-3 space-y-3" aria-label="Review queue">
        <Panel title="Review queue" subtitle="Machine proposals awaiting optional human review.">
          {!jobId ? <EmptyState title="No completed CV job">Select a job above.</EmptyState>
            : runsLoading ? <LoadingState label="Loading proposal runs…" />
              : runsError ? <ErrorState message={runsError} />
                : !runs.length ? <EmptyState title="No proposal runs for this job">Run the automated identity workflow on the Processing page to generate machine proposals.</EmptyState>
                  : (
                    <ReviewQueueList matchId={matchId} runs={runs} runId={runId} onRunChange={(id) => setParam('run', id)}
                      queue={queue} queueError={queueError} selectedGroupId={timeline?.proposal_group_id ?? groupId}
                      onSelectGroup={(id) => setParam('group', id)}
                      unresolvedCount={runs.find((r) => r.proposal_run_id === runId)?.summary?.unresolved_tracklets ?? null}
                      onOpenPairReview={onOpenPairReview} />
                  )}
        </Panel>
        {pending.length > 0 && (
          <Panel title="Pending submissions" subtitle="Saved locally so an interrupted submission can be retried exactly.">
            <ul className="space-y-2">
              {pending.map((p) => (
                <li key={p.request.idempotency_key} className="rounded border border-amber-800/60 bg-amber-950/20 p-2 text-[11px] space-y-1">
                  <div className="text-amber-200">{p.proposalLabel || 'Manual'} · {p.lastStatus || 'sent, outcome unknown'}</div>
                  <div className="text-slate-400">key <IdCode id={p.request.idempotency_key} keep={12} /> · {p.request.selected_tracklet_ids?.length ?? 0} tracklets</div>
                  <div className="flex flex-wrap gap-1">
                    <button type="button" className={buttonCls.secondary} disabled={busy !== null} onClick={() => retryExact(p)}>
                      <RefreshCw className="w-3 h-3" />Retry exact submission
                    </button>
                    {p.batchId && <button type="button" className={buttonCls.ghost} disabled={busy !== null} onClick={() => checkPending(p)}>Check status</button>}
                    <button type="button" className={buttonCls.ghost} onClick={() => discardPending(p)} title="Forget locally; committed decisions stay committed">Forget</button>
                  </div>
                </li>
              ))}
            </ul>
          </Panel>
        )}
      </aside>

      {/* CENTRE */}
      <section className="lg:col-span-6 space-y-3" aria-label="Selected proposal">
        {!groupId ? (
          <Panel><EmptyState title="Select a proposal group">Machine proposal groups are suggestions only. Pick one from the queue to inspect its evidence.</EmptyState></Panel>
        ) : timelineError ? <ErrorState message={timelineError} onRetry={() => setRefresh((r) => r + 1)} />
          : !timeline || !selection ? <Panel><LoadingState label="Loading proposal timeline…" /></Panel> : (
            <>
              <Panel
                title={<span className="flex flex-wrap items-center gap-2"><ProposalChip label={timeline.proposal_label} runId={timeline.proposal_run_id} />
                  <MachineStatusBadge status={timeline.machine_status} stale={stale} />
                  <ReviewStateBadge state={timeline.review_state.review_state} />
                  {timeline.extended_multicue && <Tone tone="amber">multi-cue (experimental)</Tone>}</span>}
                subtitle={<>Not a player identity. Scores are uncalibrated similarities.{timeline.review_flags.length ? ` Flags: ${timeline.review_flags.join(', ')}.` : ''}</>}
              >
                <MatchVideoPlayer ref={video} matchId={matchId} clockVerified={clockVerified} title="Registered source video (seek with the buttons below)" />
              </Panel>
              {stale && <Notice tone="warning">This proposal run is STALE ({timeline.freshness.changed_dependencies.join(', ')}). It can be inspected but not accepted; regenerate proposals first.</Notice>}

              <Panel title="Appearance timeline" subtitle="Chronological members. Genuine observations only; synthetic (interpolated) rows extend the full extent but never count as visibility.">
                <ol className="space-y-2">
                  {members.map((m, index) => {
                    const excluded = selection.excludedIds.includes(m.tracklet_id)
                    const gap = timeline.gaps.find((g) => g.to_tracklet_id === m.tracklet_id)
                    return (
                      <li key={m.tracklet_id} className="space-y-2">
                        {gap && (
                          <div className="flex flex-wrap items-center gap-2 pl-3 text-[11px] text-slate-400 border-l-2 border-dashed border-slate-700 ml-2">
                            <span>gap {formatGapSeconds(gap.genuine_gap_seconds)} · {gap.gap_kind === 'NOT_OBSERVED' ? 'not observed by the tracker (not a confirmed exit)' : gap.gap_kind.toLowerCase()}</span>
                            {(() => { const t = gapSeekTargets(gap, clockVerified !== false); return <>
                              {t.before && <button type="button" className={buttonCls.ghost} onClick={() => video.current?.seek(t.before!.seconds)}>▶ before gap {formatMediaSeconds(t.before.seconds)}</button>}
                              {t.after && <button type="button" className={buttonCls.ghost} onClick={() => video.current?.seek(t.after!.seconds)}>▶ after gap {formatMediaSeconds(t.after.seconds)}</button>}
                            </> })()}
                          </div>
                        )}
                        <div className={cn('rounded-lg border p-2.5 space-y-2', excluded ? 'border-slate-800 bg-slate-950/20 opacity-60' : 'border-slate-700 bg-slate-950/40')}>
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex flex-wrap items-center gap-2 text-xs">
                              <span className="text-slate-500">{index + 1}.</span>
                              <TrackletChip id={m.tracklet_id} />
                              <Tone tone={m.role === 'AUTHORITATIVE_MEMBER' ? 'emerald' : 'indigo'}>{m.role === 'AUTHORITATIVE_MEMBER' ? 'human-linked member' : 'machine-proposed'}</Tone>
                              {m.current_canonical_identity_id && <span className="text-[11px] text-slate-400">currently in <IdCode id={m.current_canonical_identity_id} /> ({m.current_canonical_state})</span>}
                            </div>
                            <label className="flex items-center gap-1.5 text-[11px] text-slate-300">
                              <input type="checkbox" checked={!excluded} onChange={() => setSelection(toggleExclusion(selection, m.tracklet_id))}
                                aria-label={`Include ${trackletLabel(m.tracklet_id)} in the review selection`} />
                              include
                            </label>
                          </div>
                          <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5 text-[11px] text-slate-400">
                            <span>first {formatMediaSeconds(m.first_genuine_seconds)} (f{m.first_genuine_frame ?? '—'})</span>
                            <span>last {formatMediaSeconds(m.last_genuine_seconds)} (f{m.last_genuine_frame ?? '—'})</span>
                            <span>{m.genuine_observation_count ?? '—'} genuine obs · {m.genuine_interval_count} interval(s)</span>
                            <span>{m.full_extent.synthetic_row_count} synthetic rows (excluded)</span>
                          </div>
                          {(m.review_issues as any[])?.length > 0 && (
                            <Notice tone="warning">Open review issue: {(m.review_issues as any[]).map((i) => `${i.issue_id || ''} ${i.kind || ''}`).join('; ')}</Notice>
                          )}
                          {m.quality && <div className="text-[11px] text-amber-200">Quality: {String((m.quality as any).status || '')} {((m.quality as any).flags || []).join(', ')}</div>}
                          <EvidenceStrip evidence={m.representative_evidence} label={trackletLabel(m.tracklet_id)}
                            onEnlarge={(src, caption) => setCrops((c) => (c.some((x) => x.src === src) ? c : [...c, { src, caption }].slice(-4)))} />
                          <div className="flex flex-wrap gap-1">
                            {appearanceSeekTargets(m, clockVerified !== false).map((t) => (
                              <button key={t.label} type="button" className={buttonCls.ghost} onClick={() => video.current?.seek(t.seconds)}>
                                <PlayCircle className="w-3 h-3" />{t.label} {formatMediaSeconds(t.seconds)}
                              </button>
                            ))}
                          </div>
                        </div>
                      </li>
                    )
                  })}
                </ol>
                <div className="mt-2 flex flex-wrap gap-2">
                  <button type="button" className={buttonCls.ghost} onClick={() => setSelection(selectAll(selection))}>Select all</button>
                  <span className="text-[11px] text-slate-500 self-center">Selected {selectedIds(selection).length} of {selection.memberIds.length}. Excluding a tracklet only changes this selection; it never records that the players differ.</span>
                </div>
              </Panel>
            </>
          )}
      </section>

      {/* RIGHT */}
      <aside className="lg:col-span-3 space-y-3" aria-label="Review actions">
        <Panel title="Reviewer">
          <ReviewerNameField value={reviewer} onChange={onReviewerChange} compact />
        </Panel>
        {timeline && selection && (
          <>
            <Panel title="Relationships" subtitle="Supporting edges join the selection; competing edges stay unresolved.">
              <ul className="space-y-1.5">
                {timeline.supporting_relationships.map((r) => (
                  <RelationshipRow key={r.relationship_id} rel={r} kind="supporting"
                    rejected={timeline.review_state.rejected_relationship_ids.includes(r.relationship_id)}
                    deferred={timeline.review_state.deferred_relationship_ids.includes(r.relationship_id)}
                    onReject={() => setDispositionDialog({ action: 'REJECT_RELATIONSHIP', relationship: r.relationship_id, title: 'Reject relationship', text: 'Records that you do not accept this suggested link. It is NOT a cannot-link and does not prove the players differ.' })}
                    onDefer={() => setDispositionDialog({ action: 'DEFER_RELATIONSHIP', relationship: r.relationship_id, title: 'Defer relationship (uncertain)', text: 'Leaves the relationship unresolved for later inspection.' })}
                    onDifferent={() => setDifferentDialog({ a: String(r.earlier_tracklet_id), b: String(r.later_tracklet_id), key: newIdempotencyKey('dp'), relationship: r.relationship_id })} />
                ))}
                {timeline.competing_relationships.slice(0, 8).map((r) => (
                  <RelationshipRow key={r.relationship_id} rel={r} kind="competing" />
                ))}
                {timeline.competing_relationships.length > 8 && <li className="text-[11px] text-slate-500">+{timeline.competing_relationships.length - 8} more competing relationships</li>}
              </ul>
            </Panel>

            <Panel title="Review plan" subtitle="Read-only. The backend validates the whole resulting identity.">
              <div className="space-y-2">
                <button type="button" className={buttonCls.secondary} disabled={busy !== null || stale} onClick={generatePlan}>
                  <ClipboardCheck className="w-3.5 h-3.5" />{busy === 'plan' ? 'Planning…' : plan && planKey !== currentKey ? 'Selection changed — regenerate plan' : 'Generate review plan'}
                </button>
                {planError && <ErrorState message={planError} />}
                {plan && description && (
                  <PlanSummary plan={plan} description={description} outdated={planKey !== currentKey}
                    onAddLink={(a, b) => setLinkDialog({ a, b })}
                    onRemoveLink={(a, b) => setSelection(removeHumanLink(selection, a, b))}
                    humanLinks={selection.additionalLinks}
                    onAcknowledge={() => setSelection({ ...selection, acknowledgeWarnings: true })} />
                )}
                <button type="button" className={buttonCls.primary} disabled={gate.length > 0} onClick={() => setConfirmOpen(true)}
                  aria-describedby="confirm-gate">
                  <CheckCircle2 className="w-3.5 h-3.5" />Confirm and commit…
                </button>
                {gate.length > 0 && (
                  <ul id="confirm-gate" className="text-[11px] text-slate-500 list-disc pl-4">
                    {gate.map((g) => <li key={g}>{GATE_MESSAGES[g]}</li>)}
                  </ul>
                )}
              </div>
            </Panel>

            {outcome && (
              <Notice tone={outcome.tone}>
                <div className="font-semibold">{outcome.title}{outcome.batchId ? <> · <IdCode id={outcome.batchId} keep={10} /></> : null}</div>
                <div>{outcome.message}</div>
                {outcome.nextAction === 'RECOVER_PROJECTIONS' && <button type="button" className={cn(buttonCls.secondary, 'mt-2')} onClick={() => setRecoverOpen(true)}>Run projection recovery…</button>}
                {outcome.nextAction === 'RETRY_SAME_REQUEST' && <div className="mt-1">Use “Retry exact submission” in Pending submissions.</div>}
                {outcome.nextAction === 'REBUILD_PLAN' && <div className="mt-1">The previous plan was discarded. Generate a fresh plan and confirm again.</div>}
              </Notice>
            )}
            {message && <Notice tone={message.tone}>{message.text}</Notice>}

            <Panel title="Other decisions" subtitle="Rejection and deferral are review state only.">
              <div className="flex flex-wrap gap-1.5">
                <button type="button" className={buttonCls.secondary} disabled={Boolean(reviewerProblem) || busy !== null}
                  onClick={() => setDispositionDialog({ action: 'REJECT_PROPOSAL', title: 'Reject proposal', text: 'You do not accept this machine grouping. No identity event is recorded and no cannot-link is created.' })}>
                  <XCircle className="w-3.5 h-3.5" />Reject proposal
                </button>
                <button type="button" className={buttonCls.secondary} disabled={Boolean(reviewerProblem) || busy !== null}
                  onClick={() => setDispositionDialog({ action: 'DEFER_PROPOSAL', title: 'Defer (uncertain)', text: 'Leaves the group unresolved and pending for later review.' })}>
                  Defer (uncertain)
                </button>
                {timeline.review_state.review_state !== 'UNREVIEWED' && (
                  <button type="button" className={buttonCls.ghost} disabled={Boolean(reviewerProblem) || busy !== null}
                    onClick={() => setDispositionDialog({ action: 'REOPEN_PROPOSAL', title: 'Reopen proposal', text: 'Clears a group-level reject or defer.' })}>Reopen</button>
                )}
                {selection.excludedIds.map((t) => (
                  <button key={t} type="button" className={buttonCls.ghost} disabled={Boolean(reviewerProblem) || busy !== null}
                    onClick={() => setDispositionDialog({ action: 'EXCLUDE_MEMBER', tracklet: t, title: `Save exclusion of ${trackletLabel(t)}`, text: 'Remembers the exclusion for later sessions. It is not a cannot-link.' })}>
                    Save exclusion of {trackletLabel(t)}
                  </button>
                ))}
                <button type="button" className={buttonCls.danger} disabled={Boolean(reviewerProblem) || busy !== null || members.length < 2}
                  onClick={() => setDifferentDialog({ a: members[0].tracklet_id, b: members[1].tracklet_id, key: newIdempotencyKey('dp') })}>
                  <Split className="w-3.5 h-3.5" />Different players…
                </button>
              </div>
            </Panel>
          </>
        )}
      </aside>

      {/* Confirmation */}
      <Dialog open={confirmOpen && Boolean(plan && description && selection)} title="Confirm human review decision" onClose={() => setConfirmOpen(false)} wide
        footer={<>
          <button type="button" className={buttonCls.secondary} onClick={() => setConfirmOpen(false)}>Back</button>
          <button type="button" className={buttonCls.primary} disabled={gate.length > 0} onClick={submitConfirmed}>
            Commit {plan?.operations.length ?? 0} decision(s) as {reviewer.trim() || '—'}
          </button>
        </>}>
        {plan && description && selection && (
          <>
            <Notice tone="info">{description.headline}</Notice>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              <div>
                <div className="font-semibold text-slate-200 mb-1">Will be associated</div>
                <div className="flex flex-wrap gap-1">{description.associatedTrackletIds.map((t) => <TrackletChip key={t} id={t} />)}</div>
              </div>
              <div>
                <div className="font-semibold text-slate-200 mb-1">Excluded (stay unresolved, no cannot-link)</div>
                <div className="flex flex-wrap gap-1">{description.excludedTrackletIds.length ? description.excludedTrackletIds.map((t) => <TrackletChip key={t} id={t} />) : <span className="text-slate-500">none</span>}</div>
              </div>
            </div>
            <div>
              <div className="font-semibold text-slate-200 mb-1">Identity effect</div>
              {description.createsNewIdentity
                ? <p>A new anonymous <strong>PROVISIONAL</strong> canonical identity will be created. Its P-number is allocated by the backend at commit; it is not roster-verified.</p>
                : description.affectedIdentity
                  ? <p>Existing identity <CanonicalChip number={description.affectedIdentity.display_player_number} state="PROVISIONAL" cid={description.affectedIdentity.canonical_identity_id} /> {description.mergesIdentities ? 'absorbs the other selected identities (it keeps its ID and number)' : 'is extended (ID and number unchanged)'}.</p>
                  : null}
            </div>
            <div>
              <div className="font-semibold text-slate-200 mb-1">Operations ({plan.operations.length} link_tracklets events)</div>
              <ol className="list-decimal pl-5 space-y-0.5">
                {plan.operations.map((o) => (
                  <li key={o.index}>{trackletLabel(o.subject_tracklet_id)} ↔ {trackletLabel(o.object_tracklet_id)} <span className="text-slate-500">({o.relationship_source === 'HUMAN_ADDED' ? 'your explicit link' : o.relationship_id})</span></li>
                ))}
              </ol>
            </div>
            <p className="text-slate-400">{description.unresolvedRelationshipCount} other relationship(s) remain unresolved. Validation: {plan.validation.status}; checked {plan.validation.constraints_checked.length} constraints on the whole resulting identity. The batch is durable and resumable but not atomic: if it is interrupted, retry the exact same submission.</p>
            <label className="block">Notes (optional)
              <textarea value={notes} onChange={(e) => setNotes(e.target.value)} maxLength={1500} rows={2}
                className="mt-1 w-full rounded bg-slate-950 border border-slate-700 p-2 text-xs text-white" />
            </label>
          </>
        )}
      </Dialog>

      {/* Disposition */}
      <Dialog open={Boolean(dispositionDialog)} title={dispositionDialog?.title || ''} onClose={() => setDispositionDialog(null)}
        footer={<>
          <button type="button" className={buttonCls.secondary} onClick={() => setDispositionDialog(null)}>Cancel</button>
          <button type="button" className={buttonCls.primary} disabled={Boolean(reviewerProblem) || busy !== null} onClick={recordDisposition}>Record as {reviewer.trim() || '—'}</button>
        </>}>
        <p>{dispositionDialog?.text}</p>
        {reviewerProblem && <Notice tone="warning">{reviewerProblem}</Notice>}
      </Dialog>

      {/* DIFFERENT_PERSON */}
      <Dialog open={Boolean(differentDialog)} title="Declare: different players (authoritative)" onClose={() => setDifferentDialog(null)} wide
        footer={<>
          <button type="button" className={buttonCls.secondary} onClick={() => setDifferentDialog(null)}>Cancel</button>
          <button type="button" className={buttonCls.danger} disabled={Boolean(reviewerProblem) || busy !== null || !differentDialog || differentDialog.a === differentDialog.b}
            onClick={submitDifferentPerson}>Record cannot-link as {reviewer.trim() || '—'}</button>
        </>}>
        {differentDialog && timeline && (
          <>
            <Notice tone="warning">This records an authoritative <strong>cannot_link_tracklets</strong> event: these two tracklets show different players. It constrains every future decision. Use Reject or Defer if you are only unsure.</Notice>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {(['a', 'b'] as const).map((side) => (
                <label key={side} className="space-y-1 block">
                  <span>Tracklet {side.toUpperCase()}</span>
                  <select value={differentDialog[side]} onChange={(e) => setDifferentDialog({ ...differentDialog, [side]: e.target.value, key: newIdempotencyKey('dp') })}
                    className="w-full px-2 py-1 rounded bg-slate-950 border border-slate-700">
                    {members.map((m) => <option key={m.tracklet_id} value={m.tracklet_id}>{trackletLabel(m.tracklet_id)}</option>)}
                  </select>
                  <EvidenceStrip evidence={members.find((m) => m.tracklet_id === differentDialog[side])?.representative_evidence} label={trackletLabel(differentDialog[side])}
                    onEnlarge={(src, caption) => setCrops([{ src, caption }])} />
                </label>
              ))}
            </div>
            {reviewerProblem && <Notice tone="warning">{reviewerProblem}</Notice>}
          </>
        )}
      </Dialog>

      {/* Explicit human link (only for disconnected selections; never generated automatically) */}
      <Dialog open={Boolean(linkDialog)} title="Add an explicit human link" onClose={() => setLinkDialog(null)} wide
        footer={<>
          <button type="button" className={buttonCls.secondary} onClick={() => setLinkDialog(null)}>Cancel</button>
          <button type="button" className={buttonCls.primary} disabled={!linkDialog || linkDialog.a === linkDialog.b}
            onClick={() => { if (linkDialog && selection) setSelection(addHumanLink(selection, linkDialog.a, linkDialog.b)); setLinkDialog(null) }}>
            Add link to the selection (then regenerate the plan)
          </button>
        </>}>
        {linkDialog && timeline && (
          <>
            <p>The machine proposal does not connect these tracklets. Add a link only if the visual evidence shows the same player. It becomes a link event only after you confirm the regenerated plan.</p>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {(['a', 'b'] as const).map((side) => (
                <label key={side} className="space-y-1 block">
                  <span>Tracklet {side.toUpperCase()}</span>
                  <select value={linkDialog[side]} onChange={(e) => setLinkDialog({ ...linkDialog, [side]: e.target.value })}
                    className="w-full px-2 py-1 rounded bg-slate-950 border border-slate-700">
                    {selection && selectedIds(selection).map((t) => <option key={t} value={t}>{trackletLabel(t)}</option>)}
                  </select>
                  <EvidenceStrip evidence={members.find((m) => m.tracklet_id === linkDialog[side])?.representative_evidence} label={trackletLabel(linkDialog[side])}
                    onEnlarge={(src, caption) => setCrops([{ src, caption }])} />
                </label>
              ))}
            </div>
          </>
        )}
      </Dialog>

      <Dialog open={recoverOpen} title="Rebuild identity projections" onClose={() => setRecoverOpen(false)}
        footer={<>
          <button type="button" className={buttonCls.secondary} onClick={() => setRecoverOpen(false)}>Cancel</button>
          <button type="button" className={buttonCls.primary} disabled={Boolean(reviewerProblem) || busy !== null} onClick={runRecovery}>Rebuild projections</button>
        </>}>
        <p>Rebuilds the derived projections (decisions, canonical identities, memory) from the authoritative audit history. It does not add, remove or change any human decision.</p>
      </Dialog>

      <CropViewer items={crops} onClose={() => setCrops([])} onRemove={(src) => setCrops((c) => c.filter((x) => x.src !== src))} />
    </div>
  )
}

function RelationshipRow({ rel, kind, rejected, deferred, onReject, onDefer, onDifferent }: {
  rel: Record<string, any>; kind: 'supporting' | 'competing'; rejected?: boolean; deferred?: boolean
  onReject?: () => void; onDefer?: () => void; onDifferent?: () => void
}) {
  return (
    <li className={cn('rounded border p-1.5 text-[11px] space-y-1', kind === 'supporting' ? 'border-slate-700' : 'border-slate-800 opacity-80')}>
      <div className="flex flex-wrap items-center gap-1">
        <Tone tone={kind === 'supporting' ? 'indigo' : 'slate'}>{kind}</Tone>
        <TrackletChip id={String(rel.earlier_tracklet_id)} /><span className="text-slate-500">→</span><TrackletChip id={String(rel.later_tracklet_id)} />
        {rejected && <Tone tone="rose">rejected</Tone>}{deferred && <Tone tone="amber">deferred</Tone>}
      </div>
      <div className="text-slate-400">
        appearance {formatScore(rel.appearance_similarity)} · margin {typeof rel.margin === 'number' ? rel.margin.toFixed(3) : '—'} · gap {formatGapSeconds(rel.genuine_gap_seconds)}
        {rel.decision ? ` · ${String(rel.decision).toLowerCase()}` : ''}
      </div>
      {(rel.used_unmasked_fallback || rel.visibility_mask_status === 'ALL_ZERO_UNAVAILABLE') && (
        <div className="text-amber-300/90">Part visibility unavailable: unmasked appearance fallback.</div>
      )}
      {rel.cues && typeof rel.cues === 'object' && rel.cues.other_cues === undefined && (
        <div className="text-slate-500">cues: {Object.entries(rel.cues as Record<string, any>).map(([k, v]) => `${k}=${v?.available === false ? 'n/a' : typeof v?.score === 'number' ? v.score.toFixed(2) : '?'}`).join(' · ')}</div>
      )}
      {kind === 'supporting' && (
        <div className="flex flex-wrap gap-1">
          {onReject && <button type="button" className={buttonCls.ghost} onClick={onReject}>Reject</button>}
          {onDefer && <button type="button" className={buttonCls.ghost} onClick={onDefer}>Defer</button>}
          {onDifferent && <button type="button" className={buttonCls.ghost} onClick={onDifferent}>Different players…</button>}
        </div>
      )}
    </li>
  )
}

function PlanSummary({ plan, description, outdated, onAddLink, onRemoveLink, humanLinks, onAcknowledge }: {
  plan: GroupReviewPlan; description: ReturnType<typeof describePlan>; outdated: boolean
  onAddLink: (a: string, b: string) => void; onRemoveLink: (a: string, b: string) => void
  humanLinks: Array<[string, string]>; onAcknowledge: () => void
}) {
  const tone = description.validity === 'VALID' ? 'success' : description.validity === 'NOTHING_TO_COMMIT' ? 'info' : 'warning'
  return (
    <div className="space-y-2">
      {outdated && <Notice tone="warning">The selection changed after this plan was generated.</Notice>}
      <Notice tone={tone}>
        <div className="flex items-center gap-1.5 font-semibold">
          {description.validity === 'VALID' ? <CheckCircle2 className="w-3.5 h-3.5" /> : <AlertTriangle className="w-3.5 h-3.5" />}
          {plan.plan_status}
        </div>
        <div>{description.headline}</div>
      </Notice>
      {description.validity === 'DISCONNECTED' && (
        <div className="space-y-1 text-[11px]">
          <div className="text-slate-300">Disconnected components:</div>
          {description.components.map((c, i) => (
            <div key={i} className="flex flex-wrap items-center gap-1"><span className="text-slate-500">{i + 1}.</span>{c.map((t) => <TrackletChip key={t} id={t} />)}</div>
          ))}
          {description.components.length >= 2 && (
            <button type="button" className={buttonCls.ghost} onClick={() => onAddLink(description.components[0][0], description.components[1][0])}>
              <Link2 className="w-3 h-3" />Add an explicit human link with evidence…
            </button>
          )}
        </div>
      )}
      {description.validity === 'REFUSED' && plan.validation.blocking_conflicts.length > 0 && (
        <ul className="text-[11px] text-rose-200 list-disc pl-4">
          {plan.validation.blocking_conflicts.map((c, i) => (
            <li key={i}>{String(c.type)}: {(c.tracklets || []).map((t: any) => t.tracklet_id).join(' ↔ ')}</li>
          ))}
          <li className="text-slate-400 list-none -ml-4 mt-1">Hard conflicts cannot be overridden.</li>
        </ul>
      )}
      {description.validity === 'ACKNOWLEDGEMENT_REQUIRED' && (
        <button type="button" className={buttonCls.ghost} onClick={onAcknowledge}>Acknowledge temporal warnings (then regenerate)</button>
      )}
      {humanLinks.length > 0 && (
        <div className="text-[11px] text-slate-400">Explicit human links in this selection:
          {humanLinks.map(([a, b]) => (
            <span key={`${a}-${b}`} className="ml-1 inline-flex items-center gap-1">{trackletLabel(a)}↔{trackletLabel(b)}
              <button type="button" className="underline" onClick={() => onRemoveLink(a, b)}>remove</button></span>
          ))}
        </div>
      )}
      <div className="text-[11px] text-slate-500">Plan <IdCode id={plan.plan_id} /> · revision <IdCode id={plan.canonical_revision} /></div>
    </div>
  )
}

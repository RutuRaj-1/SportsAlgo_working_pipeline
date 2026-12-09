// frontend/src/components/identity/EvaluationDashboardSection.tsx
import React, { useCallback, useEffect, useMemo, useState } from 'react'
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Download,
  Loader2,
  Play,
  RefreshCw,
  ShieldAlert,
} from 'lucide-react'
import type {
  GroundTruthDatasetManifest,
  ProcessingJob,
  ReconciliationStatusResponse,
  ReIDEvaluationDetailResponse,
  ReIDEvaluationManifest,
  ReIDEvaluationQueryRecord,
  ReIDMetricSummary,
} from '@/types'
import {
  fetchGroundTruthDatasets,
  fetchReconciliationRuns,
  fetchReIDEvaluation,
  fetchReIDEvaluationQueries,
  fetchReIDEvaluations,
  getReIDEvaluationExportUrl,
  runReIDEvaluation,
} from '@/services/api'
import {
  candidateScopeTitle,
  formatEvalRate,
  formatMrr,
  GAP_BUCKET_DISPLAY,
} from '@/lib/evaluationState'
import { StatusBadge } from '@/components/ui/StatusBadge'

interface EvaluationDashboardSectionProps {
  matchId: string
  matchName: string
  jobId: string | null
  completedJobs: ProcessingJob[]
  onSelectJob: (jobId: string) => void
}

const QUERY_PAGE_SIZE = 25

export const EvaluationDashboardSection: React.FC<EvaluationDashboardSectionProps> = ({
  matchId,
  matchName,
  jobId,
  completedJobs,
  onSelectJob,
}) => {
  const [datasets, setDatasets] = useState<GroundTruthDatasetManifest[]>([])
  const [recRuns, setRecRuns] = useState<ReconciliationStatusResponse[]>([])
  const [evalRuns, setEvalRuns] = useState<ReIDEvaluationManifest[]>([])

  const [selectedDatasetId, setSelectedDatasetId] = useState('')
  const [selectedRecRunId, setSelectedRecRunId] = useState('')
  const [selectedEvalRunId, setSelectedEvalRunId] = useState('')
  const [evalDetail, setEvalDetail] = useState<ReIDEvaluationDetailResponse | null>(null)

  const [queries, setQueries] = useState<ReIDEvaluationQueryRecord[]>([])
  const [queriesTotal, setQueriesTotal] = useState(0)
  const [queryOffset, setQueryOffset] = useState(0)
  const [gapFilter, setGapFilter] = useState('all')
  const [verdictFilter, setVerdictFilter] = useState('all')
  const [trackletFilter, setTrackletFilter] = useState('')

  const [loading, setLoading] = useState(false)
  const [runningEval, setRunningEval] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  const frozenDatasets = useMemo(
    () => datasets.filter((d) => d.dataset_status === 'FROZEN' && d.integrity_status !== 'CORRUPT'),
    [datasets]
  )

  const loadInputsAndRuns = useCallback(async () => {
    if (!matchId) return
    setLoading(true)
    setError(null)
    try {
      const [dsResp, evalResp, recResp] = await Promise.all([
        fetchGroundTruthDatasets(matchId, jobId || undefined),
        fetchReIDEvaluations(matchId, jobId || undefined),
        jobId ? fetchReconciliationRuns(matchId, jobId) : Promise.resolve({ runs: [] as ReconciliationStatusResponse[] }),
      ])
      const allDs = dsResp.datasets || []
      setDatasets(allDs)
      const firstFrozen = allDs.find((d) => d.dataset_status === 'FROZEN' && d.integrity_status !== 'CORRUPT')
      setSelectedDatasetId((prev) =>
        allDs.some((d) => d.dataset_id === prev && d.dataset_status === 'FROZEN')
          ? prev
          : firstFrozen?.dataset_id || ''
      )

      const healthyRecs = (recResp.runs || []).filter((r) => r.reconciliation_run_id)
      setRecRuns(healthyRecs)
      setSelectedRecRunId((prev) =>
        healthyRecs.some((r) => r.reconciliation_run_id === prev)
          ? prev
          : healthyRecs[0]?.reconciliation_run_id || ''
      )

      const evRuns = evalResp.runs || []
      setEvalRuns(evRuns)
      if (evRuns.length > 0) {
        setSelectedEvalRunId((prev) =>
          evRuns.some((r) => r.evaluation_run_id === prev) ? prev : evRuns[0].evaluation_run_id
        )
      } else {
        setSelectedEvalRunId('')
        setEvalDetail(null)
        setQueries([])
        setQueriesTotal(0)
      }
    } catch (err: any) {
      setError(err?.message || 'Failed to load evaluation inputs.')
    } finally {
      setLoading(false)
    }
  }, [matchId, jobId])

  useEffect(() => {
    loadInputsAndRuns()
  }, [loadInputsAndRuns])

  const loadSelectedEvaluation = useCallback(async () => {
    if (!matchId || !selectedEvalRunId) {
      setEvalDetail(null)
      setQueries([])
      setQueriesTotal(0)
      return
    }
    setLoading(true)
    setError(null)
    try {
      const [detailResp, queriesResp] = await Promise.all([
        fetchReIDEvaluation(matchId, selectedEvalRunId),
        fetchReIDEvaluationQueries(matchId, selectedEvalRunId, {
          gap_bucket: gapFilter,
          verdict: verdictFilter,
          tracklet_id: trackletFilter.trim() || undefined,
          limit: QUERY_PAGE_SIZE,
          offset: queryOffset,
        }),
      ])
      setEvalDetail(detailResp)
      setQueries(queriesResp.queries || [])
      setQueriesTotal(queriesResp.total || 0)
    } catch (err: any) {
      setError(err?.message || 'Failed to load evaluation run details.')
    } finally {
      setLoading(false)
    }
  }, [matchId, selectedEvalRunId, gapFilter, verdictFilter, trackletFilter, queryOffset])

  useEffect(() => {
    loadSelectedEvaluation()
  }, [loadSelectedEvaluation])

  const handleRunEvaluation = async () => {
    if (!selectedDatasetId || !selectedRecRunId) {
      setError('Select both a FROZEN ground-truth dataset and an existing Prompt 05 reconciliation run.')
      return
    }
    setRunningEval(true)
    setError(null)
    setNotice(null)
    try {
      const result = await runReIDEvaluation(matchId, {
        dataset_id: selectedDatasetId,
        reconciliation_run_id: selectedRecRunId,
        job_id: jobId || undefined,
      })
      setNotice(
        result.idempotent_reuse
          ? `Reused verified evaluation run ${result.evaluation_run_id}.`
          : `Completed Re-ID evaluation run ${result.evaluation_run_id}.`
      )
      setSelectedEvalRunId(result.evaluation_run_id)
      setEvalDetail(result)
      await loadInputsAndRuns()
    } catch (err: any) {
      setError(err?.message || 'Evaluation run failed.')
    } finally {
      setRunningEval(false)
    }
  }

  const m = evalDetail?.metrics
  const ov: ReIDMetricSummary | undefined = m?.overall
  const queryPages = Math.max(1, Math.ceil(queriesTotal / QUERY_PAGE_SIZE))
  const currentQueryPage = Math.floor(queryOffset / QUERY_PAGE_SIZE) + 1

  return (
    <div className="space-y-5">
      {/* Evaluation Runner Controls */}
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-3">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <BarChart3 className="w-5 h-5 text-emerald-400" />
              <h2 className="text-sm font-semibold text-white">Quantitative Player Re-ID Evaluation</h2>
              <span className="px-2 py-0.5 rounded bg-amber-500/15 border border-amber-500/30 text-[11px] font-medium text-amber-300">
                MatchCalibrator = NOT_CALIBRATED · SHADOW_MODE
              </span>
            </div>
            <p className="text-xs text-slate-400 mt-1">
              Measures retrieval accuracy of persisted Prompt 05 candidates against an immutable FROZEN ground-truth dataset for {matchName}. Never modifies CV tracks or reconciliation outputs.
            </p>
          </div>
          <div className="flex items-center gap-2 text-xs">
            <select
              aria-label="Select CV Job for Evaluation"
              value={jobId || ''}
              onChange={(e) => onSelectJob(e.target.value)}
              className="px-2.5 py-1.5 bg-slate-950 border border-slate-700 rounded-lg text-white"
            >
              {completedJobs.length === 0 && <option value="">No completed CV job</option>}
              {completedJobs.map((j) => (
                <option key={j.job_id} value={j.job_id}>
                  {j.job_id} ({j.pipeline_id})
                </option>
              ))}
            </select>
            <button
              type="button"
              onClick={loadInputsAndRuns}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200"
            >
              <RefreshCw className="w-3.5 h-3.5" /> Refresh
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-end text-xs">
          <label className="md:col-span-4 space-y-1">
            <span className="text-slate-400">Frozen Ground-Truth Dataset</span>
            <select
              aria-label="Select Frozen Ground Truth Dataset"
              value={selectedDatasetId}
              onChange={(e) => setSelectedDatasetId(e.target.value)}
              className="w-full px-3 py-2 bg-slate-950 border border-slate-700 rounded-lg text-white"
            >
              {frozenDatasets.length === 0 && <option value="">No FROZEN dataset available (freeze in Ground Truth tab)</option>}
              {frozenDatasets.map((d) => (
                <option key={d.dataset_id} value={d.dataset_id}>
                  {d.dataset_id} · rev {d.dataset_revision} · {d.dataset_split} ({d.annotation_completeness?.identified_count || 0} IDs)
                </option>
              ))}
            </select>
          </label>

          <label className="md:col-span-4 space-y-1">
            <span className="text-slate-400">Reconciliation Run to Evaluate</span>
            <select
              aria-label="Select Reconciliation Run"
              value={selectedRecRunId}
              onChange={(e) => setSelectedRecRunId(e.target.value)}
              className="w-full px-3 py-2 bg-slate-950 border border-slate-700 rounded-lg text-white"
            >
              {recRuns.length === 0 && <option value="">No Prompt 05 reconciliation runs found</option>}
              {recRuns.map((r) => (
                <option key={r.reconciliation_run_id || 'unknown'} value={r.reconciliation_run_id || ''}>
                  {r.reconciliation_run_id} · {r.reconciliation_mode} · {r.candidate_count} candidates
                </option>
              ))}
            </select>
          </label>

          <div className="md:col-span-4 flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={runningEval || !selectedDatasetId || !selectedRecRunId}
              onClick={handleRunEvaluation}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold disabled:opacity-40"
            >
              {runningEval ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
              Run Re-ID Evaluation
            </button>

            <select
              aria-label="Select Existing Evaluation Run"
              value={selectedEvalRunId}
              onChange={(e) => {
                setSelectedEvalRunId(e.target.value)
                setQueryOffset(0)
              }}
              className="flex-1 min-w-[160px] px-2.5 py-2 bg-slate-950 border border-slate-700 rounded-lg text-white"
            >
              {evalRuns.length === 0 && <option value="">No evaluation runs yet</option>}
              {evalRuns.map((r) => (
                <option key={r.evaluation_run_id} value={r.evaluation_run_id}>
                  {r.evaluation_run_id} ({r.reconciliation_mode})
                </option>
              ))}
            </select>
          </div>
        </div>

        {datasets.length === 0 ? (
          <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3 text-xs text-slate-300">
            <strong>Status: NO_GROUND_TRUTH</strong> — Create and freeze an independent blind ground-truth dataset in the <strong>Ground Truth (Blind)</strong> tab before Re-ID accuracy can be measured.
          </div>
        ) : frozenDatasets.length === 0 ? (
          <div className="bg-amber-500/10 border border-amber-500/30 rounded-lg p-3 text-xs text-amber-200 flex items-center gap-2">
            <ShieldAlert className="w-4 h-4 shrink-0 text-amber-400" />
            <span>
              <strong>Status: DRAFT_GROUND_TRUTH / EVALUATION_BLOCKED</strong> — Only DRAFT ground-truth datasets exist. Freeze a dataset in the <strong>Ground Truth</strong> tab first.
            </span>
          </div>
        ) : recRuns.length === 0 ? (
          <div className="bg-sky-500/10 border border-sky-500/30 rounded-lg p-3 text-xs text-sky-200">
            <strong>Status: FROZEN_GROUND_TRUTH · NO_RECONCILIATION_RUN</strong> — Run reconciliation in the Reconciliation tab to generate candidates to benchmark.
          </div>
        ) : !evalDetail ? (
          <div className="bg-emerald-500/10 border border-emerald-500/30 rounded-lg p-3 text-xs text-emerald-200">
            <strong>Status: FROZEN_GROUND_TRUTH READY</strong> — Select frozen dataset and reconciliation run above, then click <strong>Run Re-ID Evaluation</strong>.
          </div>
        ) : null}
      </div>

      {error && (
        <div className="bg-rose-500/10 border border-rose-500/30 text-rose-200 text-xs px-4 py-3 rounded-lg flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0 text-rose-400" />
          <span>{error}</span>
        </div>
      )}
      {notice && (
        <div className="bg-emerald-500/10 border border-emerald-500/30 text-emerald-200 text-xs px-4 py-3 rounded-lg flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 shrink-0 text-emerald-400" />
          <span>{notice}</span>
        </div>
      )}

      {/* Evaluation Results View */}
      {evalDetail && m && ov && (
        <div className="space-y-5">
          {/* Provenance, Calibration & Scope Warnings */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <StatusBadge status={m.evaluation_status} />
                <StatusBadge status={m.reconciliation_mode} />
                <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-200 font-medium">
                  Dataset: {evalDetail.dataset_id} (rev {evalDetail.dataset_revision} · {evalDetail.split_scope})
                </span>
                <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-200 font-medium">
                  Frame Tracking MOTA/IDF1/HOTA: {m.frame_level_tracking_metrics.status}
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {(['json', 'csv', 'markdown'] as const).map((fmt) => (
                  <a
                    key={fmt}
                    href={getReIDEvaluationExportUrl(matchId, evalDetail.evaluation_run_id, fmt)}
                    download
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs text-white border border-slate-700"
                  >
                    <Download className="w-3.5 h-3.5" />
                    {fmt.toUpperCase()}
                  </a>
                ))}
              </div>
            </div>

            {m.warnings.length > 0 && (
              <ul className="space-y-1 text-xs text-amber-200 bg-amber-500/10 border border-amber-500/25 rounded-lg p-3">
                {m.warnings.map((w, idx) => (
                  <li key={idx} className="flex items-start gap-2">
                    <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
                    <span>{w}</span>
                  </li>
                ))}
              </ul>
            )}
          </div>

          {/* KPI Summary Strip */}
          <div className="grid grid-cols-2 md:grid-cols-6 gap-3">
            {[
              { label: 'Recall@1', val: formatEvalRate(ov.recall_at_1, ov.metric_status), sub: `${ov.queries_with_correct_top_1}/${ov.evaluable_query_count}` },
              { label: 'Recall@5', val: formatEvalRate(ov.recall_at_5, ov.metric_status), sub: `${ov.queries_with_correct_top_5}/${ov.evaluable_query_count}` },
              { label: 'Precision@1', val: formatEvalRate(ov.precision_at_1, ov.metric_status), sub: 'Known Rank-1' },
              { label: 'MRR', val: formatMrr(ov.mrr, ov.metric_status), sub: 'Mean Reciprocal Rank' },
              { label: 'Candidate Coverage', val: formatEvalRate(ov.candidate_coverage, ov.metric_status), sub: `${ov.queries_with_any_candidate}/${ov.evaluable_query_count}` },
              { label: 'Wrong-ID Cand Rate', val: formatEvalRate(ov.wrong_identity_candidate_rate, ov.metric_status), sub: `${ov.wrong_identity_candidates_total}/${ov.known_gt_candidates_total}` },
            ].map((card) => (
              <div key={card.label} className="bg-slate-900 border border-slate-800 rounded-xl p-3">
                <div className="text-[11px] text-slate-400">{card.label}</div>
                <div className="text-lg font-bold text-white mt-0.5">{card.val}</div>
                <div className="text-[11px] text-slate-500 mt-0.5">{card.sub}</div>
              </div>
            ))}
          </div>

          {/* Candidate-Type Breakdown (Never Collapsing Categories) */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3">
            <h3 className="text-sm font-semibold text-white">Performance by Candidate & Evidence Category</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead className="text-slate-400 border-b border-slate-800">
                  <tr>
                    <th className="py-2 pr-3">Evaluation Category</th>
                    <th className="py-2 px-2">Queries</th>
                    <th className="py-2 px-2">Coverage</th>
                    <th className="py-2 px-2">Recall@1</th>
                    <th className="py-2 px-2">Recall@5</th>
                    <th className="py-2 px-2">Precision@1</th>
                    <th className="py-2 px-2">Precision@5</th>
                    <th className="py-2 px-2">MRR</th>
                    <th className="py-2 px-2">Wrong-ID Rate</th>
                    <th className="py-2 pl-2">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800 text-slate-200">
                  {Object.entries(m.by_candidate_type).map(([scope, row]) => (
                    <tr key={scope}>
                      <td className="py-2 pr-3 font-medium text-white">{candidateScopeTitle(scope)}</td>
                      <td className="py-2 px-2">{row.evaluable_query_count}</td>
                      <td className="py-2 px-2">{formatEvalRate(row.candidate_coverage, row.metric_status)}</td>
                      <td className="py-2 px-2 font-semibold text-emerald-300">{formatEvalRate(row.recall_at_1, row.metric_status)}</td>
                      <td className="py-2 px-2">{formatEvalRate(row.recall_at_5, row.metric_status)}</td>
                      <td className="py-2 px-2">{formatEvalRate(row.precision_at_1, row.metric_status)}</td>
                      <td className="py-2 px-2">{formatEvalRate(row.precision_at_5, row.metric_status)}</td>
                      <td className="py-2 px-2">{formatMrr(row.mrr, row.metric_status)}</td>
                      <td className="py-2 px-2 text-rose-300">{formatEvalRate(row.wrong_identity_candidate_rate, row.metric_status)}</td>
                      <td className="py-2 pl-2">
                        <StatusBadge status={row.metric_status} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* 7-Bucket Temporal Gap Breakdown */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-white">Reappearance Gap Stratification (7 Required Buckets)</h3>
                <p className="text-xs text-slate-400">
                  Evaluates identity recovery across disappearance durations, highlighting the 15–20 second primary target window.
                </p>
              </div>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead className="text-slate-400 border-b border-slate-800">
                  <tr>
                    <th className="py-2 pr-3">Temporal Gap Bucket</th>
                    <th className="py-2 px-2">Queries</th>
                    <th className="py-2 px-2">Overall Recall@1</th>
                    <th className="py-2 px-2">Overall Recall@5</th>
                    <th className="py-2 px-2">Overall MRR</th>
                    <th className="py-2 px-2">Tracklet Recall@1</th>
                    <th className="py-2 px-2">Player Recall@1</th>
                    <th className="py-2 pl-2">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800 text-slate-200">
                  {GAP_BUCKET_DISPLAY.map((spec) => {
                    const row = m.by_gap_bucket.find((g) => g.bucket_id === spec.id)
                    const gOv = row?.overall
                    const gTr = row?.tracklet_reappearance
                    const gPl = row?.player_reappearance
                    return (
                      <tr
                        key={spec.id}
                        className={spec.primary ? 'bg-emerald-500/10 border-l-2 border-emerald-400' : ''}
                      >
                        <td className="py-2 pr-3 font-medium text-white">
                          {spec.label}
                          {spec.primary && (
                            <span className="ml-2 px-1.5 py-0.5 rounded bg-emerald-500/20 text-[10px] text-emerald-300">
                              PRIMARY
                            </span>
                          )}
                        </td>
                        <td className="py-2 px-2">{gOv?.evaluable_query_count ?? 0}</td>
                        <td className="py-2 px-2 font-semibold text-emerald-300">
                          {formatEvalRate(gOv?.recall_at_1, gOv?.metric_status)}
                        </td>
                        <td className="py-2 px-2">{formatEvalRate(gOv?.recall_at_5, gOv?.metric_status)}</td>
                        <td className="py-2 px-2">{formatMrr(gOv?.mrr, gOv?.metric_status)}</td>
                        <td className="py-2 px-2">{formatEvalRate(gTr?.recall_at_1, gTr?.metric_status)}</td>
                        <td className="py-2 px-2">{formatEvalRate(gPl?.recall_at_1, gPl?.metric_status)}</td>
                        <td className="py-2 pl-2">
                          <StatusBadge status={gOv?.metric_status || 'INSUFFICIENT_EVALUATION_DATA'} />
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Quality Strata + Exclusions */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-2.5 text-xs">
              <h3 className="text-sm font-semibold text-white">Quality & Condition Strata</h3>
              <div className="space-y-1.5">
                {Object.entries(m.quality_strata.by_visibility_mask_status).map(([k, val]) => (
                  <div key={`vis_${k}`} className="flex items-center justify-between bg-slate-950 border border-slate-800 rounded px-3 py-2">
                    <span className="text-slate-300">Visibility: <strong>{k}</strong> ({val.evaluable_query_count} q)</span>
                    <span className="text-emerald-300 font-semibold">R@1 {formatEvalRate(val.recall_at_1, val.metric_status)}</span>
                  </div>
                ))}
                {Object.entries(m.quality_strata.by_condition_tag).map(([k, val]) => (
                  <div key={`tag_${k}`} className="flex items-center justify-between bg-slate-950 border border-slate-800 rounded px-3 py-2">
                    <span className="text-slate-300">Tag: <strong>{k}</strong> ({val.evaluable_query_count} q)</span>
                    <span className="text-emerald-300 font-semibold">R@1 {formatEvalRate(val.recall_at_1, val.metric_status)}</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-2.5 text-xs">
              <h3 className="text-sm font-semibold text-white">Excluded & Non-Evaluable Tracklet Counts</h3>
              {Object.keys(m.exclusion_counts).length === 0 ? (
                <div className="text-slate-400">No tracklet exclusions recorded.</div>
              ) : (
                <div className="space-y-1.5 max-h-56 overflow-y-auto">
                  {Object.entries(m.exclusion_counts).map(([reason, cnt]) => (
                    <div key={reason} className="flex items-center justify-between bg-slate-950 border border-slate-800 rounded px-3 py-2">
                      <span className="text-slate-300 font-mono text-[11px]">{reason}</span>
                      <span className="text-white font-semibold">{cnt}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>

          {/* Per-Query Evaluation Inspector */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-white">Per-Query Evaluation Breakdown ({queriesTotal})</h3>
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <select
                  aria-label="Filter Query Gap Bucket"
                  value={gapFilter}
                  onChange={(e) => {
                    setGapFilter(e.target.value)
                    setQueryOffset(0)
                  }}
                  className="px-2.5 py-1.5 bg-slate-950 border border-slate-700 rounded-lg text-white"
                >
                  <option value="all">All Gap Buckets</option>
                  {GAP_BUCKET_DISPLAY.map((g) => (
                    <option key={g.id} value={g.id}>
                      {g.label}
                    </option>
                  ))}
                </select>
                <select
                  aria-label="Filter Query Top-1 Verdict"
                  value={verdictFilter}
                  onChange={(e) => {
                    setVerdictFilter(e.target.value)
                    setQueryOffset(0)
                  }}
                  className="px-2.5 py-1.5 bg-slate-950 border border-slate-700 rounded-lg text-white"
                >
                  <option value="all">All Top-1 Verdicts</option>
                  <option value="CORRECT">CORRECT</option>
                  <option value="WRONG_IDENTITY">WRONG_IDENTITY</option>
                  <option value="UNRESOLVED_TARGET">UNRESOLVED_TARGET</option>
                  <option value="NO_CANDIDATE">NO_CANDIDATE</option>
                </select>
                <input
                  type="text"
                  value={trackletFilter}
                  onChange={(e) => {
                    setTrackletFilter(e.target.value)
                    setQueryOffset(0)
                  }}
                  placeholder="Tracklet ID..."
                  className="px-2.5 py-1.5 bg-slate-950 border border-slate-700 rounded-lg text-white"
                />
              </div>
            </div>

            {loading ? (
              <div className="p-6 text-center text-xs text-slate-400">Loading evaluated queries...</div>
            ) : queries.length === 0 ? (
              <div className="p-6 text-center text-xs text-slate-400 bg-slate-950 border border-slate-800 rounded-lg">
                No evaluated queries match current filters.
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="text-slate-400 border-b border-slate-800">
                    <tr>
                      <th className="py-2 pr-3">Query Tracklet</th>
                      <th className="py-2 px-2">GT Identity</th>
                      <th className="py-2 px-2">Expected Gap</th>
                      <th className="py-2 px-2">Top-1 Verdict</th>
                      <th className="py-2 pl-2">Retrieved Candidates</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800 text-slate-200">
                    {queries.map((q) => (
                      <tr key={q.tracklet_id}>
                        <td className="py-2 pr-3">
                          <div className="font-medium text-white">#{q.source_track_id} ({q.tracklet_id})</div>
                          <div className="text-[10px] text-slate-400">
                            {q.first_seen_timestamp.toFixed(1)}s–{q.last_seen_timestamp.toFixed(1)}s
                          </div>
                        </td>
                        <td className="py-2 px-2 font-mono text-sky-300">{q.gt_identity_key}</td>
                        <td className="py-2 px-2">
                          {typeof q.expected_gap_seconds === 'number' ? `${q.expected_gap_seconds.toFixed(2)}s` : 'First sighting'}
                        </td>
                        <td className="py-2 px-2">
                          <StatusBadge status={q.top_1_verdict} />
                        </td>
                        <td className="py-2 pl-2">
                          {q.evaluated_candidates.length === 0 ? (
                            <span className="text-slate-500">No candidates generated</span>
                          ) : (
                            <div className="flex flex-wrap gap-1.5">
                              {q.evaluated_candidates.slice(0, 3).map((c) => (
                                <span
                                  key={c.candidate_id}
                                  className={`px-2 py-0.5 rounded border text-[10px] ${
                                    c.verdict === 'CORRECT'
                                      ? 'bg-emerald-500/15 border-emerald-500/30 text-emerald-200'
                                      : c.verdict === 'WRONG_IDENTITY'
                                        ? 'bg-rose-500/15 border-rose-500/30 text-rose-200'
                                        : 'bg-slate-800 border-slate-700 text-slate-300'
                                  }`}
                                >
                                  #{c.candidate_rank} {c.target_player_id || c.target_tracklet_id} (cos={' '}
                                  {typeof c.appearance_similarity === 'number' ? c.appearance_similarity.toFixed(3) : '—'} ·{' '}
                                  {c.verdict})
                                </span>
                              ))}
                            </div>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {queriesTotal > QUERY_PAGE_SIZE && (
              <div className="flex items-center justify-between pt-2 border-t border-slate-800 text-xs text-slate-300">
                <span>
                  Page {currentQueryPage} / {queryPages} ({queriesTotal} queries)
                </span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={queryOffset === 0}
                    onClick={() => setQueryOffset(Math.max(0, queryOffset - QUERY_PAGE_SIZE))}
                    className="p-1.5 rounded border border-slate-700 disabled:opacity-40"
                  >
                    <ChevronLeft className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    disabled={queryOffset + QUERY_PAGE_SIZE >= queriesTotal}
                    onClick={() => setQueryOffset(queryOffset + QUERY_PAGE_SIZE)}
                    className="p-1.5 rounded border border-slate-700 disabled:opacity-40"
                  >
                    <ChevronRight className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  )
}

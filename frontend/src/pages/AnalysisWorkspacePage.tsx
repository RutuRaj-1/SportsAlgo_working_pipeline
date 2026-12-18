// frontend/src/pages/AnalysisWorkspacePage.tsx
import React, { lazy, Suspense, useEffect, useMemo, useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { MatchOverviewPanel } from '../components/overview/MatchOverviewPanel'
// Phase 9B: analytics are code-split and load independently of the overview (incremental rendering).
const MatchAnalyticsPanel = lazy(() => import('../components/analytics/MatchAnalyticsPanel'))
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Download,
  Eye,
  Film,
  Info,
  Layers,
  Loader2,
  Play,
  RefreshCw,
  Search,
  ShieldCheck,
  UserCheck,
} from 'lucide-react'
import {
  fetchAnalysisSummary,
  fetchMatch,
  fetchPlayerAnalytics,
  fetchTracklets,
  generateJobAnnotatedVideo,
  generateMatchIdentity,
} from '../services/api'
import { useMatchStore } from '../store/useMatchStore'
import { StatusBadge } from '../components/ui/StatusBadge'
import {
  computePagination,
  DEFAULT_TRACKLET_PAGE_SIZE,
  filterTrackletsLocally,
  LIFECYCLE_STATE_OPTIONS,
  resolveWorkspaceTrackletViewState,
  REVIEW_ACTION_FILTER_OPTIONS,
} from '../lib/trackletState'
import { cn } from '../lib/utils'
import type { AnalysisSummary, Match, MatchPlayerAnalytics, Tracklet } from '../types'

export const AnalysisWorkspacePage: React.FC = () => {
  const { matchId: routeMatchId } = useParams<{ matchId: string }>()
  const { activeMatchId, setActiveMatch } = useMatchStore()
  const matchId = routeMatchId || activeMatchId

  const [match, setMatch] = useState<Match | null>(null)
  const [summary, setSummary] = useState<AnalysisSummary | null>(null)
  const [playerAnalytics, setPlayerAnalytics] = useState<MatchPlayerAnalytics | null>(null)
  const [tracklets, setTracklets] = useState<Tracklet[]>([])
  const [trackletsTotal, setTrackletsTotal] = useState(0)
  const [pageOffset, setPageOffset] = useState(0)
  const [initialized, setInitialized] = useState(false)
  const [lineageAvailable, setLineageAvailable] = useState(false)
  const [activeJobId, setActiveJobId] = useState<string | null>(null)
  const [selectedTrack, setSelectedTrack] = useState<Tracklet | null>(null)
  const [searchQuery, setSearchQuery] = useState('')
  const [urlParams] = useSearchParams()
  const [lifecycleFilter, setLifecycleFilter] = useState<string>('all')
  const [reviewFilter, setReviewFilter] = useState<string>('all')

  const [loading, setLoading] = useState(true)
  const [trackletsLoading, setTrackletsLoading] = useState(false)
  const [generatingIdentity, setGeneratingIdentity] = useState(false)
  const [renderingOverlay, setRenderingOverlay] = useState(false)
  const [showOverlayPlayer, setShowOverlayPlayer] = useState(false)
  const [overlayError, setOverlayError] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [trackletsError, setTrackletsError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  const loadWorkspace = async (opts?: { offset?: number; lifecycle?: string; review?: string; silent?: boolean }) => {
    if (!matchId) {
      setLoading(false)
      return
    }
    const targetOffset = opts?.offset ?? pageOffset
    const targetLifecycle = opts?.lifecycle ?? lifecycleFilter
    const targetReview = opts?.review ?? reviewFilter
    try {
      if (!opts?.silent) setLoading(true)
      setError(null)
      const [matchRes, summaryRes, playerRes] = await Promise.all([
        fetchMatch(matchId),
        fetchAnalysisSummary(matchId),
        fetchPlayerAnalytics(matchId).catch(() => null),
      ])
      setMatch(matchRes)
      setActiveMatch(matchRes)
      setSummary(summaryRes)
      setPlayerAnalytics(playerRes)

      try {
        setTrackletsLoading(true)
        setTrackletsError(null)
        const trackletsRes = await fetchTracklets(matchId, {
          job_id: summaryRes?.job_id ?? undefined,
          lifecycle_state: targetLifecycle,
          review_status: targetReview,
          limit: DEFAULT_TRACKLET_PAGE_SIZE,
          offset: targetOffset,
        })
        const list = trackletsRes.tracklets || []
        setTracklets(list)
        setTrackletsTotal(trackletsRes.total ?? list.length)
        setInitialized(Boolean(trackletsRes.initialized))
        setLineageAvailable(Boolean(trackletsRes.lineage_available))
        setActiveJobId(trackletsRes.job_id ?? summaryRes?.job_id ?? null)
        setSelectedTrack((prev) => {
          if (prev && list.some((item) => item.track_id === prev.track_id)) {
            return list.find((item) => item.track_id === prev.track_id) || list[0] || null
          }
          return list[0] || null
        })
      } catch (tErr: any) {
        setTracklets([])
        setTrackletsTotal(0)
        setTrackletsError(tErr?.message || 'Failed to load tracklet records from backend.')
      } finally {
        setTrackletsLoading(false)
      }
    } catch (err: any) {
      setError(err?.message || 'Failed to inspect match analysis state.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    setPageOffset(0)
    loadWorkspace({ offset: 0 })
  }, [matchId])

  const loadTrackletPage = async (nextOffset: number, nextLifecycle = lifecycleFilter, nextReview = reviewFilter) => {
    if (!matchId) return
    try {
      setTrackletsLoading(true)
      setTrackletsError(null)
      const trackletsRes = await fetchTracklets(matchId, {
        job_id: activeJobId ?? summary?.job_id ?? undefined,
        lifecycle_state: nextLifecycle,
        review_status: nextReview,
        limit: DEFAULT_TRACKLET_PAGE_SIZE,
        offset: nextOffset,
      })
      const list = trackletsRes.tracklets || []
      setPageOffset(nextOffset)
      setTracklets(list)
      setTrackletsTotal(trackletsRes.total ?? list.length)
      setInitialized(Boolean(trackletsRes.initialized))
      setLineageAvailable(Boolean(trackletsRes.lineage_available))
      setActiveJobId(trackletsRes.job_id ?? summary?.job_id ?? null)
      setSelectedTrack(list[0] || null)
    } catch (tErr: any) {
      setTrackletsError(tErr?.message || 'Failed to fetch paginated tracklets.')
    } finally {
      setTrackletsLoading(false)
    }
  }

  const handleGenerateIdentity = async () => {
    if (!matchId) return
    const targetJobId = activeJobId || summary?.job_id || undefined
    try {
      setGeneratingIdentity(true)
      setTrackletsError(null)
      setNotice(null)
      const res = await generateMatchIdentity(matchId, {
        job_id: targetJobId,
        extract_crops: true,
      })
      const counts = res.manifest?.counts || {}
      setNotice(
        `Generated ${counts.tracklets ?? 0} tracklets, ${counts.crops_extracted ?? 0} crops, ` +
          `${counts.valid_reference_features ?? 0} Swin6 reference feature(s), and proposals for ` +
          `${counts.tracklets_with_candidates ?? 0} tracklet(s).`
      )
      setPageOffset(0)
      await loadWorkspace({ offset: 0, silent: true })
    } catch (err: any) {
      setTrackletsError(err?.message || 'Failed to generate identity evidence for this CV job.')
    } finally {
      setGeneratingIdentity(false)
    }
  }

  const handleRenderAnnotatedVideo = async (force = false) => {
    const targetJobId = summary?.job_id || activeJobId
    if (!matchId || !targetJobId) return
    try {
      setRenderingOverlay(true)
      setOverlayError(null)
      setNotice(null)
      const res = await generateJobAnnotatedVideo(matchId, targetJobId, { force })
      setNotice(
        res.message ||
          `Annotated tracking video (${res.annotated_video?.filename || 'annotated_overlay.mp4'}) is ready.`
      )
      await loadWorkspace({ offset: pageOffset, silent: true })
    } catch (err: any) {
      setOverlayError(err?.message || 'Failed to render annotated tracking video.')
    } finally {
      setRenderingOverlay(false)
    }
  }

  const filteredTracklets = useMemo(
    () =>
      filterTrackletsLocally(tracklets, {
        searchQuery,
        lifecycleFilter,
        reviewFilter,
      }),
    [tracklets, searchQuery, lifecycleFilter, reviewFilter]
  )

  const pagination = useMemo(
    () => computePagination(trackletsTotal, DEFAULT_TRACKLET_PAGE_SIZE, pageOffset),
    [trackletsTotal, pageOffset]
  )

  const trackletViewState = useMemo(
    () =>
      resolveWorkspaceTrackletViewState({
        loading,
        summaryError: error,
        trackletsError,
        summary,
        initialized,
        filteredCount: filteredTracklets.length,
      }),
    [loading, error, trackletsError, summary, initialized, filteredTracklets.length]
  )

  if (!matchId) {
    return (
      <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-10 text-center max-w-xl mx-auto mt-8">
        <BarChart3 className="w-10 h-10 text-slate-500 mx-auto mb-3" />
        <h2 className="text-lg font-semibold text-white">No Match Selected</h2>
        <p className="text-sm text-slate-400 mt-1 mb-5">
          Select a match first to inspect tracking summaries, embeddings, and candidate tracklets.
        </p>
        <Link
          to="/matches"
          className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold text-sm"
        >
          Browse Matches
        </Link>
      </div>
    )
  }

  if (loading) {
    return (
      <div className="flex items-center justify-center py-20 text-slate-400 gap-2 text-sm">
        <Loader2 className="w-5 h-5 animate-spin text-emerald-400" />
        Loading analysis workspace...
      </div>
    )
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 text-xs text-slate-400 mb-1">
            <Link to={`/matches/${matchId}`} className="hover:text-slate-200">
              {match?.name || 'Match'}
            </Link>
            <span>/</span>
            <span className="text-emerald-400 font-medium">Analysis Workspace</span>
          </div>
          <h1 className="text-2xl font-bold text-white tracking-tight">
            Tracking & Appearance Analysis Workspace
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Inspect verified CV outputs, tracklet continuity, Swin6 quality gates, and identity proposals.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <Link
            to={`/matches/${matchId}/processing`}
            className="px-3.5 py-2 rounded-lg border border-slate-700 hover:border-slate-600 bg-slate-900 text-slate-200 text-sm font-medium"
          >
            Processing Config
          </Link>
          <Link
            to={`/matches/${matchId}/review`}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold text-sm"
          >
            <UserCheck className="w-4 h-4" />
            Human Verification Queue
          </Link>
        </div>
      </div>

      {/* Phase 9A: match identity overview (machine vs human-reviewed coverage vs accuracy, from GET /overview) */}
      <MatchOverviewPanel matchId={matchId} jobId={urlParams.get('job')} proposalRunId={urlParams.get('run')} />
      <Suspense fallback={<div className="text-xs text-slate-500">Loading analytics module…</div>}>
        <MatchAnalyticsPanel matchId={matchId} jobId={urlParams.get('job')} proposalRunId={urlParams.get('run')} />
      </Suspense>

      {error && (
        <div className="bg-rose-500/10 border border-rose-500/30 text-rose-300 text-sm px-4 py-3 rounded-lg flex items-center justify-between gap-3">
          <span>{error}</span>
          <button
            type="button"
            onClick={() => loadWorkspace({ offset: pageOffset })}
            className="px-3 py-1 rounded bg-rose-500/20 hover:bg-rose-500/30 text-rose-200 text-xs font-semibold"
          >
            Retry
          </button>
        </div>
      )}
      {notice && (
        <div className="bg-emerald-500/10 border border-emerald-500/30 text-emerald-300 text-sm px-4 py-3 rounded-lg flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 shrink-0" />
          <span>{notice}</span>
        </div>
      )}

      {/* Explicit State When Real Analysis Output Does Not Exist (HTTP 404 -> summary === null) */}
      {!summary ? (
        <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-8 space-y-5">
          <div className="flex items-start gap-4">
            <div className="p-3 rounded-xl bg-amber-500/10 border border-amber-500/30 text-amber-400 shrink-0">
              <Info className="w-6 h-6" />
            </div>
            <div className="space-y-2">
              <h2 className="text-lg font-semibold text-white">
                No Completed CV Analysis Artifacts Found for This Match
              </h2>
              <p className="text-sm text-slate-300 leading-relaxed max-w-3xl">
                `/api/matches/{matchId}/analysis-summary` returned no generated analysis record (HTTP 404).
                No fabricated tracklets, fake accuracy numbers, or dummy heatmaps are shown.
              </p>
              <p className="text-xs text-slate-400 leading-relaxed max-w-3xl">
                Real Parquet tracklet telemetry (`stage_9_final.parquet`), Swin6 embedding quality metrics
                (`stage_2b_embeddings.parquet`), and artifact manifests appear here once a CV pipeline run completes.
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2">
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-4">
              <div className="text-xs text-slate-500 mb-1">Match Footage Status</div>
              <div className="text-sm font-medium text-white">
                {match?.video_uploaded ? match.video_filename : 'No video uploaded yet'}
              </div>
            </div>
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-4">
              <div className="text-xs text-slate-500 mb-1">Current Match State</div>
              {match ? <StatusBadge status={match.status} /> : <span className="text-sm text-slate-400">—</span>}
            </div>
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-4">
              <div className="text-xs text-slate-500 mb-1">Next Operational Step</div>
              <Link
                to={`/matches/${matchId}/processing`}
                className="text-sm font-medium text-emerald-400 hover:text-emerald-300"
              >
                Upload video & review processing config →
              </Link>
            </div>
          </div>
        </div>
      ) : (
        <>
          {/* Real Tracking Telemetry KPIs */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div
              className="bg-slate-900/70 border border-slate-800 rounded-xl p-4"
              title="Individual YOLO player detections after NMS across processed frames (frame-level observations, not unique players)."
            >
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Detection Observations</span>
                <Film className="w-4 h-4 text-sky-400" />
              </div>
              <div className="text-2xl font-bold text-white tabular-nums mt-2">
                {summary.total_detections.toLocaleString()}
              </div>
              <div className="text-[11px] text-slate-500 mt-1 tabular-nums">
                {summary.total_frames.toLocaleString()} frames @ {summary.fps.toFixed(1)} fps
              </div>
            </div>

            <div
              className="bg-slate-900/70 border border-slate-800 rounded-xl p-4"
              title="Final Stage 9 continuous/stitched trajectory fragments (one physical player may have multiple fragmented tracklets across occlusions)."
            >
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Final Stage 9 Tracklets</span>
                <Layers className="w-4 h-4 text-emerald-400" />
              </div>
              <div className="text-2xl font-bold text-white tabular-nums mt-2">
                {summary.total_tracklets.toLocaleString()}
              </div>
              <div className="text-[11px] text-slate-500 mt-1 tabular-nums">
                {summary.persistent_tracks_count} stage_9 fragments • mean {summary.mean_track_length_seconds.toFixed(1)}s
              </div>
            </div>

            <div className="bg-slate-900/70 border border-slate-800 rounded-xl p-4">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Valid Swin6 Embeddings</span>
                <Activity className="w-4 h-4 text-amber-400" />
              </div>
              <div className="text-2xl font-bold text-white tabular-nums mt-2">
                {summary.valid_embeddings_pct.toFixed(1)}%
              </div>
              <div className="text-[11px] text-slate-500 mt-1 tabular-nums">
                {summary.valid_embeddings_count} valid • {summary.skipped_low_res_crops_count} low-res skipped
              </div>
            </div>

            <div
              className="bg-slate-900/70 border border-slate-800 rounded-xl p-4"
              title="Tracklets with human-verified canonical identity assignments (CONFIRMED or MANUALLY_ASSIGNED). Distinct from unique canonical roster players."
            >
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Human Verification (Tracklets)</span>
                <CheckCircle2 className="w-4 h-4 text-emerald-400" />
              </div>
              <div className="text-2xl font-bold text-white tabular-nums mt-2">
                {summary.reviews.confirmed} / {summary.reviews.confirmed + summary.reviews.pending}
              </div>
              <div className="text-[11px] text-slate-500 mt-1 tabular-nums">
                {summary.reviews.pending} unassigned tracklet(s) • {summary.reviews.lifecycle_completed ?? summary.reviews.confirmed} lifecycle completed
              </div>
            </div>
          </div>

          {/* Separate Canonical Player Identity Statistics (Never Mixed With Raw Track Counts) */}
          {summary.canonical_summary && (
            <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-white">
                    Canonical Player Identity Mapping Summary
                  </h2>
                  <p className="text-xs text-slate-400">
                    Derived from verified roster player assignments only. Unverified reconciliation candidates never count as verified players.
                  </p>
                </div>
                <Link
                  to={`/matches/${matchId}/review`}
                  className="text-xs text-emerald-400 hover:underline font-medium"
                >
                  Open Canonical Player Mapping →
                </Link>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 text-xs tabular-nums">
                <div
                  className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5"
                  title="Distinct active roster players with at least one verified tracklet mapping."
                >
                  <span className="text-slate-500 block">Verified Canonical Players</span>
                  <span className="text-white font-semibold text-base">
                    {summary.canonical_summary.unique_verified_canonical_players}
                  </span>
                </div>
                <div
                  className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5"
                  title="Stage 9 tracklets linked to a verified roster player divided by eligible tracklets."
                >
                  <span className="text-slate-500 block">Verified Linked Tracklets</span>
                  <span className="text-emerald-300 font-semibold text-base">
                    {summary.canonical_summary.verified_mapped_tracklets} / {summary.canonical_summary.total_tracklets} ({summary.canonical_summary.verified_tracklet_coverage_pct.toFixed(1)}%)
                  </span>
                </div>
                <div
                  className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5"
                  title="Stage 9 tracklets without an active verified canonical player mapping."
                >
                  <span className="text-slate-500 block">Unassigned Tracklets</span>
                  <span className="text-amber-300 font-semibold text-base">
                    {summary.canonical_summary.unassigned_tracklets}
                  </span>
                </div>
                <div
                  className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5"
                  title="Unreviewed tracklets awaiting human inspection."
                >
                  <span className="text-slate-500 block">Pending Identity Review</span>
                  <span className="text-white font-semibold text-base">
                    {summary.canonical_summary.pending_identity_review_tracklets}
                  </span>
                </div>
                <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5">
                  <span className="text-slate-500 block">Rejected / Def / Unk</span>
                  <span className="text-white font-semibold text-base">
                    {summary.canonical_summary.rejected_tracklets} / {summary.canonical_summary.deferred_tracklets} / {summary.canonical_summary.unknown_tracklets}
                  </span>
                </div>
                <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5">
                  <span className="text-slate-500 block">Tracklets / Player</span>
                  <span className="text-white font-semibold text-base">
                    {summary.canonical_summary.tracklets_per_canonical_player.toFixed(2)}
                  </span>
                </div>
              </div>
            </div>
          )}

          {summary.scientific_integrity && (
            <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-4 space-y-2 text-xs text-slate-300">
              <div className="flex flex-wrap items-center gap-4">
                <span className="inline-flex items-center gap-1.5 font-semibold text-emerald-400">
                  <ShieldCheck className="w-4 h-4" />
                  Scientific Integrity Notice
                </span>
                <span>Pipeline: {summary.pipeline_used}</span>
                <span>Ground Truth Labels: {summary.scientific_integrity.ground_truth_labels_available ? 'Yes' : 'Unavailable'}</span>
                <span>Accuracy Metrics: {summary.scientific_integrity.accuracy_metrics}</span>
              </div>
              {summary.runtime_checkpoints && (
                <div className="pt-2 border-t border-slate-800/80 flex flex-wrap items-center gap-x-5 gap-y-1 text-[11px] text-slate-400 min-w-0 [overflow-wrap:anywhere]">
                  <span>
                    <strong className="text-slate-200">Job Runtime Detector:</strong>{' '}
                    <code className="text-slate-300">{summary.runtime_checkpoints.detector_model_path || 'N/A'}</code>
                    {summary.runtime_checkpoints.detector_sha256 && (
                      <span className="ml-1 font-mono text-slate-500">
                        ({summary.runtime_checkpoints.detector_sha256.slice(0, 12)})
                      </span>
                    )}
                  </span>
                  <span>
                    <strong className="text-slate-200">Job Runtime Re-ID:</strong>{' '}
                    <code className="text-slate-300">{summary.runtime_checkpoints.reid_model_path || 'N/A'}</code>
                    {summary.runtime_checkpoints.reid_sha256 && (
                      <span className="ml-1 font-mono text-slate-500">
                        ({summary.runtime_checkpoints.reid_sha256.slice(0, 12)})
                      </span>
                    )}
                  </span>
                  {summary.runtime_checkpoints.hardware_profile && (
                    <span>
                      <strong className="text-slate-200">Hardware Profile:</strong>{' '}
                      <code className="text-emerald-300">
                        {typeof summary.runtime_checkpoints.hardware_profile === 'string'
                          ? summary.runtime_checkpoints.hardware_profile
                          : summary.runtime_checkpoints.hardware_profile.profile_label || 'local'}
                      </code>
                    </span>
                  )}
                </div>
              )}
            </div>
          )}

          {summary.tracking_metrics?.summary && (
            <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold text-white">
                  Stage 1–9 Tracking & Fragmentation Telemetry (Parquet-Verified)
                </h2>
                <span className="text-xs text-slate-400 tabular-nums">
                  {summary.tracking_metrics.execution?.total_duration_sec ?? '—'}s • Peak VRAM{' '}
                  {summary.tracking_metrics.execution?.peak_vram_mb ? `${summary.tracking_metrics.execution.peak_vram_mb} MB` : 'n/a'}
                </span>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-3 text-xs">
                <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5">
                  <span className="text-slate-500 block">Fwd → Bwd</span>
                  <span className="text-white font-semibold tabular-nums">
                    {summary.tracking_metrics.summary.forward_track_count ?? '—'} → {summary.tracking_metrics.summary.backward_track_count ?? '—'}
                  </span>
                </div>
                <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5">
                  <span className="text-slate-500 block">Merged → Stitched</span>
                  <span className="text-white font-semibold tabular-nums">
                    {summary.tracking_metrics.summary.merged_track_count ?? '—'} → {summary.tracking_metrics.summary.stitched_track_count ?? '—'}
                  </span>
                </div>
                <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5">
                  <span className="text-slate-500 block">Final Tracks</span>
                  <span className="text-white font-semibold tabular-nums">
                    {summary.tracking_metrics.summary.final_track_count ?? '—'}
                  </span>
                </div>
                <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5">
                  <span className="text-slate-500 block">Short Tracklets (&lt;5 / &lt;10)</span>
                  <span className="text-white font-semibold tabular-nums">
                    {summary.tracking_metrics.summary.final_short_tracklets_lt5 ?? '—'} / {summary.tracking_metrics.summary.final_short_tracklets_lt10 ?? '—'}
                  </span>
                </div>
                <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5">
                  <span className="text-slate-500 block">Gap Events / Backfill</span>
                  <span className="text-white font-semibold tabular-nums">
                    {summary.tracking_metrics.summary.final_gap_events ?? '—'} / {summary.tracking_metrics.summary.final_synthetic_backfill_pct ?? 0}%
                  </span>
                </div>
                <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5">
                  <span className="text-slate-500 block">Overlap Pairs (IoU ≥ 0.65)</span>
                  <span className="text-white font-semibold tabular-nums">
                    {summary.tracking_metrics.summary.final_duplicate_overlap_pairs ?? '—'}
                  </span>
                </div>
              </div>
              <p className="text-[11px] text-slate-400">
                Track IDs represent spatiotemporal player trajectories, not confirmed roster identities (candidate identity association belongs to Prompt 06).
              </p>
            </div>
          )}

          {summary.job_id && (
            <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="space-y-1 min-w-0 [overflow-wrap:anywhere]">
                  <div className="flex items-center gap-2 flex-wrap">
                    <Film className="w-4 h-4 text-emerald-400" />
                    <h2 className="text-sm font-semibold text-white">
                      Annotated Tracking Overlay Video
                    </h2>
                    {summary.annotated_video?.available ? (
                      summary.annotated_video.is_outdated ? (
                        <span className="px-2 py-0.5 rounded-full text-[11px] font-medium bg-amber-500/15 text-amber-300 border border-amber-500/40">
                          Outdated (Identity Mapping Updated — Re-render Required)
                        </span>
                      ) : (
                        <span className="px-2 py-0.5 rounded-full text-[11px] font-medium bg-emerald-500/10 text-emerald-300 border border-emerald-500/30">
                          Ready ({(summary.annotated_video.size_bytes / (1024 * 1024)).toFixed(1)} MB)
                        </span>
                      )
                    ) : (
                      <span className="px-2 py-0.5 rounded-full text-[11px] font-medium bg-amber-500/10 text-amber-300 border border-amber-500/30">
                        Not Rendered Yet
                      </span>
                    )}
                  </div>
                  <p className="text-xs text-slate-400">
                    <code className="break-all">{summary.annotated_video?.relative_path || `matches/${matchId}/outputs/${summary.job_id}/annotated_overlay.mp4`}</code>
                    {' '}• Renders verified canonical player IDs + Stage 9 tracklet IDs ({summary.annotated_video?.codec || 'mp4v'}).
                    {summary.annotated_video?.identity_mapping_revision && (
                      <span className="ml-1.5 text-slate-300 font-mono">
                        rev {summary.annotated_video.identity_mapping_revision}
                        {summary.annotated_video.verified_tracklets_count != null
                          ? ` • ${summary.annotated_video.verified_tracklets_count} verified tracklet(s)`
                          : ''}
                      </span>
                    )}
                  </p>
                  {summary.annotated_video?.outdated_reason && (
                    <p className="text-[11px] text-amber-300 mt-1">{summary.annotated_video.outdated_reason}</p>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  {summary.annotated_video?.available ? (
                    <>
                      <button
                        type="button"
                        onClick={() => setShowOverlayPlayer((prev) => !prev)}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-700 hover:border-slate-600 bg-slate-950 text-slate-200 text-xs font-medium"
                      >
                        <Play className="w-3.5 h-3.5 text-emerald-400" />
                        {showOverlayPlayer ? 'Hide Preview' : 'Preview Video'}
                      </button>
                      {summary.annotated_video.download_url && (
                        <a
                          href={summary.annotated_video.download_url}
                          download={summary.annotated_video.filename}
                          className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 text-xs font-semibold"
                        >
                          <Download className="w-3.5 h-3.5" />
                          Download Annotated MP4
                        </a>
                      )}
                      <button
                        type="button"
                        disabled={renderingOverlay}
                        onClick={() => handleRenderAnnotatedVideo(true)}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-700 hover:border-slate-600 text-slate-300 text-xs font-medium disabled:opacity-50"
                      >
                        {renderingOverlay ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <RefreshCw className="w-3.5 h-3.5" />}
                        Re-render
                      </button>
                    </>
                  ) : (
                    <button
                      type="button"
                      disabled={renderingOverlay}
                      onClick={() => handleRenderAnnotatedVideo(false)}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 text-xs font-semibold disabled:opacity-50"
                    >
                      {renderingOverlay ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Film className="w-3.5 h-3.5" />}
                      {renderingOverlay ? 'Rendering Annotated MP4...' : 'Generate Annotated Video'}
                    </button>
                  )}
                </div>
              </div>

              {overlayError && (
                <div className="text-xs text-rose-300 bg-rose-500/10 border border-rose-500/30 rounded-lg px-3 py-2">
                  {overlayError}
                </div>
              )}

              {showOverlayPlayer && summary.annotated_video?.available && summary.annotated_video.stream_url && (
                <div className="space-y-2 pt-2 border-t border-slate-800">
                  <video
                    controls
                    preload="metadata"
                    src={summary.annotated_video.stream_url}
                    className="w-full max-h-[480px] rounded-lg bg-black border border-slate-800"
                  />
                  <p className="text-[11px] text-slate-500">
                    Encoded with OpenCV MPEG-4 (<code>mp4v</code>). If your browser cannot decode <code>mp4v</code> inline, use <strong>Download Annotated MP4</strong> to open it in VLC or Windows Media Player.
                  </p>
                </div>
              )}
            </div>
          )}

          {playerAnalytics && (
            <section className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-base font-semibold text-white">
                    Verified Player Match Analytics & Observed Duration
                  </h2>
                  <p className="text-xs text-slate-400">
                    Computed from unique observed frame unions across human-confirmed tracklets (zero double counting).
                  </p>
                </div>
                <div className="flex items-center gap-3 text-xs text-slate-300 tabular-nums">
                  <span>Review Completion: <strong>{playerAnalytics.summary.review_completion_pct}%</strong></span>
                  <span>Unresolved Tracklets: <strong>{playerAnalytics.summary.unresolved_tracklets}</strong></span>
                  <span>Verified Players: <strong>{playerAnalytics.summary.verified_players_count}</strong></span>
                </div>
              </div>

              {playerAnalytics.team_coverage.length > 0 && (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  {playerAnalytics.team_coverage.map((tc) => (
                    <div key={tc.team_id} className="bg-slate-950/70 border border-slate-800 rounded-lg p-3 flex items-center justify-between text-xs">
                      <div>
                        <span className="font-semibold text-white">{tc.team_name}</span>
                        <span className="text-slate-400 block">
                          {tc.verified_players_count} verified player(s) • {tc.unique_frames_with_verified_player} unique frames
                        </span>
                      </div>
                      <span className="text-emerald-400 font-semibold tabular-nums">
                        {tc.observed_duration_s != null ? `${tc.observed_duration_s.toFixed(1)}s` : `${tc.frame_coverage_pct}%`}
                      </span>
                    </div>
                  ))}
                </div>
              )}

              {playerAnalytics.per_player.length === 0 ? (
                <div className="bg-slate-950/60 border border-slate-800 rounded-lg p-4 text-xs text-slate-400">
                  No players confirmed in Human Review yet. Confirm tracklets on the Human Review page to compute per-player observed durations.
                </div>
              ) : (
                <div className="overflow-x-auto border border-slate-800 rounded-lg">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-950 text-slate-400 border-b border-slate-800">
                      <tr>
                        <th className="py-2.5 px-3">Player</th>
                        <th className="py-2.5 px-3">Team</th>
                        <th className="py-2.5 px-3">Tracklets</th>
                        <th className="py-2.5 px-3">Unique Frames</th>
                        <th className="py-2.5 px-3">Observed Player Duration</th>
                        <th className="py-2.5 px-3">First-to-Last Span</th>
                        <th className="py-2.5 px-3">Gaps</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70">
                      {playerAnalytics.per_player.map((p) => (
                        <tr key={p.player_id}>
                          <td className="py-2.5 px-3 font-semibold text-white">
                            <div>{p.player_name} {p.jersey_number ? `#${p.jersey_number}` : ''}</div>
                            {p.summary_line && (
                              <div className="text-[10px] font-mono text-emerald-300 font-normal mt-0.5">
                                {p.summary_line}
                              </div>
                            )}
                          </td>
                          <td className="py-2.5 px-3 text-slate-300">{p.team_name}</td>
                          <td className="py-2.5 px-3 text-slate-300 tabular-nums">
                            <div>{p.associated_tracklets_count} ({p.associated_tracklet_ids.join(', ')})</div>
                            {p.observed_segment_gaps && p.observed_segment_gaps.length > 0 && (
                              <div className="text-[10px] text-slate-400 mt-0.5">
                                Segment gaps: {p.observed_segment_gaps.map((g) => `${g.gap_seconds != null ? `${g.gap_seconds.toFixed(1)}s` : `${g.gap_frames}fr`}`).join(', ')}
                              </div>
                            )}
                          </td>
                          <td className="py-2.5 px-3 text-slate-300 tabular-nums">{p.total_unique_observed_frames}</td>
                          <td className="py-2.5 px-3 text-emerald-300 font-semibold tabular-nums">
                            {p.observed_player_duration_s != null ? `${p.observed_player_duration_s.toFixed(2)}s` : 'FPS n/a'}
                          </td>
                          <td className="py-2.5 px-3 text-slate-300 tabular-nums">
                            {p.first_to_last_observation_span_s != null ? `${p.first_to_last_observation_span_s.toFixed(2)}s` : `${p.first_to_last_observation_span_frames} fr`}
                          </td>
                          <td className="py-2.5 px-3 text-slate-400 tabular-nums">{p.tracklet_gaps.length}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {playerAnalytics.visibility_timeline.length > 0 && (
                <div className="space-y-1.5">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                    Observed Visibility Timeline (Tracklets vs Verified Players per Frame Window)
                  </div>
                  <div className="flex items-end gap-1 h-16 bg-slate-950/60 border border-slate-800 rounded-lg p-2 overflow-x-auto">
                    {playerAnalytics.visibility_timeline.map((bin, idx) => {
                      const pctTrack = Math.min(100, Math.max(8, bin.observed_tracklet_count * 10))
                      return (
                        <div
                          key={idx}
                          title={`Frames ${bin.start_frame}–${bin.end_frame}: ${bin.observed_tracklet_count} tracklet(s), ${bin.verified_player_count} verified player(s)`}
                          className="flex-1 min-w-[10px] flex flex-col justify-end h-full bg-slate-900 rounded-sm overflow-hidden"
                        >
                          <div style={{ height: `${pctTrack}%` }} className="bg-sky-500/40 relative">
                            {bin.verified_player_count > 0 && (
                              <div className="absolute inset-x-0 bottom-0 bg-emerald-400" style={{ height: '55%' }} />
                            )}
                          </div>
                        </div>
                      )
                    })}
                  </div>
                </div>
              )}

              <div className="text-[11px] text-slate-400 bg-slate-950/60 border border-slate-800 rounded p-2.5">
                {playerAnalytics.metric_integrity.note} Unsupported without pitch calibration/events:{' '}
                {playerAnalytics.metric_integrity.unsupported_metrics.join(', ')}.
              </div>
            </section>
          )}

          {/* Tracklets Table + Detail Inspector */}
          {trackletViewState === 'identity_uninitialized' ? (
            <div className="bg-slate-900/60 border border-amber-500/30 rounded-xl p-6 space-y-4">
              <div className="flex flex-col md:flex-row md:items-start md:justify-between gap-4">
                <div className="flex items-start gap-3">
                  <div className="p-2.5 rounded-lg bg-amber-500/10 border border-amber-500/30 text-amber-400 shrink-0">
                    <AlertTriangle className="w-5 h-5" />
                  </div>
                  <div className="space-y-1.5">
                    <h2 className="text-base font-semibold text-white">
                      Tracking Output Available — Identity Evidence Not Generated Yet
                    </h2>
                    <p className="text-xs text-slate-300 leading-relaxed max-w-3xl">
                      Stage 9 tracking finished cleanly with{' '}
                      <strong className="text-white tabular-nums">{summary.persistent_tracks_count.toLocaleString()}</strong>{' '}
                      track IDs (Match <span className="font-mono text-slate-200">{matchId}</span>, Job{' '}
                      <span className="font-mono text-slate-200">{activeJobId || summary.job_id || 'latest'}</span>), but tracklet
                      crops, Swin6 reference features, and identity proposals (
                      <span className="font-mono">identity/tracklets_index.json</span>) have not been generated yet.
                    </p>
                  </div>
                </div>
                <button
                  type="button"
                  disabled={generatingIdentity}
                  onClick={handleGenerateIdentity}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold text-xs shrink-0 disabled:opacity-50"
                >
                  {generatingIdentity ? <Loader2 className="w-4 h-4 animate-spin" /> : <RefreshCw className="w-4 h-4" />}
                  {generatingIdentity ? 'Generating Identity Evidence...' : 'Generate Tracklet Crops & Candidates'}
                </button>
              </div>
              {trackletsError && (
                <div className="bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs px-3 py-2 rounded-lg">
                  {trackletsError}
                </div>
              )}
            </div>
          ) : (
            <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
              <div className="xl:col-span-2 bg-slate-900/60 border border-slate-800 rounded-xl overflow-hidden flex flex-col">
                <div className="p-4 border-b border-slate-800 flex flex-col lg:flex-row gap-3 justify-between">
                  <div className="relative flex-1">
                    <Search className="w-4 h-4 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" />
                    <input
                      type="text"
                      value={searchQuery}
                      onChange={(e) => setSearchQuery(e.target.value)}
                      placeholder="Filter current page by track ID, team, or player..."
                      className="w-full pl-9 pr-3 py-1.5 bg-slate-950 border border-slate-800 rounded-lg text-xs text-slate-100 placeholder:text-slate-500"
                    />
                  </div>
                  <div className="flex flex-wrap gap-2">
                    <select
                      aria-label="Filter by Lifecycle State"
                      value={lifecycleFilter}
                      onChange={(e) => {
                        const val = e.target.value
                        setLifecycleFilter(val)
                        loadTrackletPage(0, val, reviewFilter)
                      }}
                      className="px-3 py-1.5 bg-slate-950 border border-slate-800 rounded-lg text-xs text-slate-100"
                    >
                      {LIFECYCLE_STATE_OPTIONS.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                    <select
                      aria-label="Filter by Review Action"
                      value={reviewFilter}
                      onChange={(e) => {
                        const val = e.target.value
                        setReviewFilter(val)
                        loadTrackletPage(0, lifecycleFilter, val)
                      }}
                      className="px-3 py-1.5 bg-slate-950 border border-slate-800 rounded-lg text-xs text-slate-100"
                    >
                      {REVIEW_ACTION_FILTER_OPTIONS.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                {trackletsError ? (
                  <div className="p-8 text-center space-y-3">
                    <div className="text-sm font-medium text-rose-300">Failed to load tracklets</div>
                    <p className="text-xs text-slate-400">{trackletsError}</p>
                    <button
                      type="button"
                      onClick={() => loadTrackletPage(pageOffset)}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs text-white"
                    >
                      <RefreshCw className="w-3.5 h-3.5" />
                      Retry Loading Tracklets
                    </button>
                  </div>
                ) : trackletsLoading ? (
                  <div className="p-10 flex items-center justify-center gap-2 text-xs text-slate-400">
                    <Loader2 className="w-4 h-4 animate-spin text-emerald-400" />
                    Loading tracklets...
                  </div>
                ) : filteredTracklets.length === 0 ? (
                  <div className="p-10 text-center text-sm text-slate-400">
                    {trackletsTotal === 0
                      ? 'No initialized tracklets match the selected lifecycle or review filter.'
                      : 'No tracklets on this page match your text search filter.'}
                  </div>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-950 text-slate-400 border-b border-slate-800">
                        <tr>
                          <th className="py-2.5 px-3">Track</th>
                          <th className="py-2.5 px-3">Frames</th>
                          <th className="py-2.5 px-3">Duration</th>
                          <th className="py-2.5 px-3">Embedding Gate</th>
                          <th className="py-2.5 px-3">Lifecycle</th>
                          <th className="py-2.5 px-3">Review</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/70">
                        {filteredTracklets.map((t) => (
                          <tr
                            key={t.track_id}
                            onClick={() => setSelectedTrack(t)}
                            className={cn(
                              'cursor-pointer transition-colors',
                              selectedTrack?.track_id === t.track_id
                                ? 'bg-emerald-500/10'
                                : 'hover:bg-slate-950/60'
                            )}
                          >
                            <td className="py-2.5 px-3 font-semibold text-white tabular-nums">
                              #{t.track_id}
                            </td>
                            <td className="py-2.5 px-3 text-slate-300 tabular-nums">
                              {t.start_frame}–{t.end_frame}
                            </td>
                            <td className="py-2.5 px-3 text-slate-300 tabular-nums">
                              {t.duration_seconds.toFixed(1)}s
                            </td>
                            <td className="py-2.5 px-3 text-slate-300">
                              {t.embedding_quality || t.embedding_status}
                            </td>
                            <td className="py-2.5 px-3">
                              <StatusBadge status={t.lifecycle_state || 'UNREVIEWED'} />
                            </td>
                            <td className="py-2.5 px-3">
                              <StatusBadge status={t.human_review_status} />
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}

                {initialized && trackletsTotal > 0 && (
                  <div className="px-4 py-3 border-t border-slate-800 bg-slate-950/50 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
                    <span className="tabular-nums">
                      Showing {pagination.startRecord}–{pagination.endRecord} of {pagination.total} tracklet(s) • Page{' '}
                      <strong className="text-slate-200">{pagination.currentPage}</strong> of{' '}
                      <strong className="text-slate-200">{pagination.totalPages}</strong>
                    </span>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        disabled={!pagination.hasPrev || trackletsLoading}
                        onClick={() => loadTrackletPage(0)}
                        className="px-2 py-1 rounded border border-slate-800 bg-slate-900 text-slate-200 disabled:opacity-40"
                      >
                        First
                      </button>
                      <button
                        type="button"
                        disabled={!pagination.hasPrev || trackletsLoading}
                        onClick={() => loadTrackletPage(pagination.prevOffset)}
                        className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-slate-800 bg-slate-900 text-slate-200 disabled:opacity-40"
                      >
                        <ChevronLeft className="w-3.5 h-3.5" />
                        Prev
                      </button>
                      <button
                        type="button"
                        disabled={!pagination.hasNext || trackletsLoading}
                        onClick={() => loadTrackletPage(pagination.nextOffset)}
                        className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-slate-800 bg-slate-900 text-slate-200 disabled:opacity-40"
                      >
                        Next
                        <ChevronRight className="w-3.5 h-3.5" />
                      </button>
                      <button
                        type="button"
                        disabled={!pagination.hasNext || trackletsLoading}
                        onClick={() => loadTrackletPage(pagination.lastPageOffset)}
                        className="px-2 py-1 rounded border border-slate-800 bg-slate-900 text-slate-200 disabled:opacity-40"
                      >
                        Last
                      </button>
                    </div>
                  </div>
                )}
              </div>

              {/* Selected Track Inspector */}
              <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 space-y-4">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 text-sm font-semibold text-white">
                    <Eye className="w-4 h-4 text-emerald-400" />
                    Tracklet Evidence Inspector
                  </div>
                  <span className="text-[11px] text-slate-400">
                    {lineageAvailable ? 'Lineage verified' : 'Lineage unavailable (legacy run)'}
                  </span>
                </div>

                {selectedTrack ? (
                  <div className="space-y-4 text-xs">
                    <div className="flex items-center justify-between border-b border-slate-800 pb-3">
                      <div>
                        <div className="text-base font-bold text-white tabular-nums">
                          {selectedTrack.tracklet_id || `Track #${selectedTrack.track_id}`}
                        </div>
                        <div className="text-slate-400 tabular-nums">
                          Original #{selectedTrack.track_id} • {selectedTrack.duration_frames} frames ({selectedTrack.duration_seconds.toFixed(1)}s)
                        </div>
                      </div>
                      <StatusBadge status={selectedTrack.lifecycle_state || selectedTrack.human_review_status} />
                    </div>

                    <div className="grid grid-cols-2 gap-2.5">
                      <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5">
                        <span className="text-slate-500 block">Mean Crop Height</span>
                        <span className="text-white font-medium tabular-nums">
                          {selectedTrack.mean_crop_height != null
                            ? `${selectedTrack.mean_crop_height} px`
                            : 'Unavailable'}
                        </span>
                      </div>
                      <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5">
                        <span className="text-slate-500 block">Embedding Gate</span>
                        <span className="text-white font-medium">
                          {selectedTrack.embedding_quality || selectedTrack.embedding_status || 'Unavailable'}
                        </span>
                      </div>
                      <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5">
                        <span className="text-slate-500 block">Canonical Player ID</span>
                        <span className="text-white font-mono text-[11px]">
                          {selectedTrack.canonical_player_id || 'null (Unverified)'}
                        </span>
                      </div>
                      <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5">
                        <span className="text-slate-500 block">Confirmed Identity</span>
                        <span className="text-white font-medium">
                          {selectedTrack.confirmed_player_name || 'Pending Review'}
                        </span>
                      </div>
                    </div>

                    {selectedTrack.lineage?.lineage_available && (
                      <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-2.5 space-y-1 text-[11px]">
                        <div className="text-slate-400 font-medium">Track Lineage ({selectedTrack.lineage.stage_6_method || 'stage_6'})</div>
                        <div className="text-slate-300 tabular-nums">
                          Stage 5: [{selectedTrack.lineage.stage_5_track_ids.join(', ')}] • Stage 3: [{selectedTrack.lineage.stage_3_forward_ids.join(', ')}] • Stage 4: [{selectedTrack.lineage.stage_4_backward_ids.join(', ')}]
                        </div>
                      </div>
                    )}

                    <div className="space-y-2">
                      <div className="text-slate-400 font-medium">
                        Representative Crops ({selectedTrack.crops?.length ?? 0})
                      </div>
                      {!selectedTrack.crops || selectedTrack.crops.length === 0 ? (
                        <div className="text-slate-500 bg-slate-950/50 border border-slate-800 rounded-lg p-3">
                          No crop image files stored for this tracklet.
                        </div>
                      ) : (
                        <div className="grid grid-cols-3 gap-2">
                          {selectedTrack.crops.map((crp) => (
                            <div key={crp.crop_id} className="bg-slate-950/70 border border-slate-800 rounded p-1.5 text-[10px]">
                              {crp.url ? (
                                <img
                                  src={crp.url}
                                  loading="lazy"
                                  alt={`${crp.slot} frame ${crp.frame_id}`}
                                  className="w-full h-20 object-contain bg-slate-900 rounded"
                                />
                              ) : (
                                <div className="w-full h-20 flex items-center justify-center bg-slate-900 rounded text-rose-300">
                                  {crp.extraction_status}
                                </div>
                              )}
                              <div className="flex justify-between text-slate-400 mt-1">
                                <span className="uppercase">{crp.slot}</span>
                                <span className="tabular-nums">f{crp.frame_id}</span>
                              </div>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>

                    <div className="space-y-2">
                      <div className="text-slate-400 font-medium">
                        Candidate Proposals ({selectedTrack.candidates.length})
                      </div>
                      {selectedTrack.candidates.length === 0 ? (
                        <div className="text-slate-500 bg-slate-950/50 border border-slate-800 rounded-lg p-3">
                          No automated candidate proposals stored for this tracklet.
                        </div>
                      ) : (
                        selectedTrack.candidates.map((cand) => (
                          <div
                            key={cand.candidate_id || cand.player_id}
                            className="bg-slate-950/70 border border-slate-800 rounded-lg p-3 space-y-1"
                          >
                            <div className="flex items-center justify-between">
                              <span className="font-semibold text-white">{cand.name}</span>
                              <span className="text-emerald-400 tabular-nums">
                                {cand.similarity_score != null
                                  ? `sim ${cand.similarity_score.toFixed(3)}`
                                  : cand.confidence != null
                                  ? `${(cand.confidence * 100).toFixed(0)}%`
                                  : 'Score n/a'}
                              </span>
                            </div>
                            <div className="text-slate-400">
                              {cand.team} • Evidence: {cand.evidence_type}
                            </div>
                          </div>
                        ))
                      )}
                    </div>
                  </div>
                ) : (
                  <div className="text-xs text-slate-400">
                    Select a tracklet row to inspect frame span, embedding quality, crops, and evidence.
                  </div>
                )}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  )
}

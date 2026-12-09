// frontend/src/pages/DashboardPage.tsx
import React from 'react'
import { Link } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  Trophy,
  Activity,
  Layers,
  UserCheck,
  Plus,
  ArrowRight,
  Clock,
  Calendar,
  Eye,
  Video,
  Cpu,
  AlertTriangle,
  CheckCircle2,
  XCircle,
} from 'lucide-react'
import { fetchDashboardStats, fetchSystemCapabilities } from '@/services/api'
import { useMatchStore } from '@/store/useMatchStore'
import { StatusBadge } from '@/components/ui/StatusBadge'
import { formatIsoTimestamp } from '@/lib/utils'

export const DashboardPage: React.FC = () => {
  const { setActiveMatchId } = useMatchStore()

  const {
    data: stats,
    isLoading,
    isError,
    error,
    refetch,
  } = useQuery({
    queryKey: ['dashboard-stats'],
    queryFn: fetchDashboardStats,
    refetchInterval: 10000,
  })

  const { data: caps, isError: capsError } = useQuery({
    queryKey: ['system-capabilities'],
    queryFn: fetchSystemCapabilities,
    staleTime: 30000,
  })

  if (isLoading) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[50vh] text-slate-400 gap-3">
        <div className="w-8 h-8 border-2 border-rose-500 border-t-transparent rounded-full animate-spin" />
        <span className="text-xs font-mono">Loading operational dashboard...</span>
      </div>
    )
  }

  if (isError || !stats) {
    return (
      <div className="p-6 rounded-xl bg-red-950/20 border border-red-900/60 text-red-200 space-y-3">
        <div className="flex items-center gap-2 font-semibold text-sm">
          <AlertTriangle className="w-4 h-4 text-red-400" />
          <span>SportsAlgo Backend Unavailable</span>
        </div>
        <p className="text-xs text-red-300/90">
          {(error as Error)?.message || 'Unable to retrieve dashboard metrics from /api/dashboard/stats.'}
        </p>
        <button
          type="button"
          onClick={() => refetch()}
          className="px-3.5 py-1.5 rounded-md bg-red-900/50 hover:bg-red-900/80 border border-red-700/60 text-xs font-medium text-white transition-colors"
        >
          Retry Connection
        </button>
      </div>
    )
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-4 border-b border-slate-800/90">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">
            Match Intelligence &amp; Identity Operations
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            Match catalogue telemetry, uploaded footage status, job queue records, and human identity review readiness.
          </p>
        </div>
        <div className="flex items-center gap-2.5">
          <Link
            to="/matches"
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md bg-[#0C1320] hover:bg-slate-800 border border-slate-700 text-slate-200 font-medium text-xs transition-colors"
          >
            <span>Browse Matches</span>
          </Link>
          <Link
            to="/matches/new"
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-rose-600 hover:bg-rose-500 text-white font-semibold text-xs tracking-wide shadow-sm shadow-rose-950 transition-colors"
          >
            <Plus className="w-4 h-4" />
            <span>Create Match</span>
          </Link>
        </div>
      </div>

      {/* KPI Metrics Row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6 gap-3.5">
        <div className="p-4 rounded-xl bg-[#0C1320] border border-slate-800/90 space-y-2">
          <div className="flex items-center justify-between text-slate-400">
            <span className="text-[11px] font-semibold uppercase tracking-wider">Total Matches</span>
            <Trophy className="w-4 h-4 text-slate-500" />
          </div>
          <div className="text-2xl font-bold text-white font-mono tabular-nums">{stats.total_matches}</div>
          <div className="text-[11px] text-slate-400">Persisted match records</div>
        </div>

        <div className="p-4 rounded-xl bg-[#0C1320] border border-slate-800/90 space-y-2">
          <div className="flex items-center justify-between text-slate-400">
            <span className="text-[11px] font-semibold uppercase tracking-wider">Uploaded Videos</span>
            <Video className="w-4 h-4 text-sky-400" />
          </div>
          <div className="text-2xl font-bold text-sky-400 font-mono tabular-nums">{stats.uploaded_videos}</div>
          <div className="text-[11px] text-slate-400">Matches with footage</div>
        </div>

        <div className="p-4 rounded-xl bg-[#0C1320] border border-slate-800/90 space-y-2">
          <div className="flex items-center justify-between text-slate-400">
            <span className="text-[11px] font-semibold uppercase tracking-wider">Queued / Running</span>
            <Activity className="w-4 h-4 text-amber-400" />
          </div>
          <div className="text-2xl font-bold text-amber-300 font-mono tabular-nums">{stats.processing_jobs}</div>
          <div className="text-[11px] text-slate-400">
            {stats.processing_jobs === 0 ? 'No active processing jobs' : 'Jobs in pipeline queue'}
          </div>
        </div>

        <div className="p-4 rounded-xl bg-[#0C1320] border border-slate-800/90 space-y-2">
          <div className="flex items-center justify-between text-slate-400">
            <span className="text-[11px] font-semibold uppercase tracking-wider">Completed Jobs</span>
            <Layers className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="text-2xl font-bold text-emerald-400 font-mono tabular-nums">{stats.completed_jobs}</div>
          <div className="text-[11px] text-slate-400">
            {stats.completed_jobs === 0 ? 'No completed analyses yet' : 'Completed CV runs'}
          </div>
        </div>

        <div className="p-4 rounded-xl bg-[#0C1320] border border-slate-800/90 space-y-2">
          <div className="flex items-center justify-between text-slate-400">
            <span className="text-[11px] font-semibold uppercase tracking-wider">Failed Jobs</span>
            <XCircle className="w-4 h-4 text-red-400" />
          </div>
          <div className="text-2xl font-bold text-red-400 font-mono tabular-nums">{stats.failed_jobs}</div>
          <div className="text-[11px] text-slate-400">Jobs ending in error</div>
        </div>

        <div className="p-4 rounded-xl bg-[#0C1320] border border-rose-950/60 space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-rose-400">Pending Reviews</span>
            <UserCheck className="w-4 h-4 text-rose-400" />
          </div>
          <div className="text-2xl font-bold text-rose-300 font-mono tabular-nums">
            {stats.pending_identity_reviews}
          </div>
          <div className="text-[11px] text-slate-400">
            {stats.pending_identity_reviews === 0 ? 'No pending reviews' : 'Awaiting human decision'}
          </div>
        </div>
      </div>

      {/* System & Model Availability Strip */}
      <div className="rounded-xl bg-[#0C1320] border border-slate-800/90 p-5 space-y-3">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-2 border-b border-slate-800/80">
          <div className="flex items-center gap-2">
            <Cpu className="w-4 h-4 text-rose-400" />
            <h2 className="text-xs font-bold uppercase tracking-wider text-white">
              System &amp; Model Availability
            </h2>
          </div>
          <Link
            to="/pipelines"
            className="text-xs text-rose-400 hover:text-rose-300 font-medium inline-flex items-center gap-1"
          >
            <span>Inspect Pipeline Registry</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </Link>
        </div>

        {capsError || !caps ? (
          <div className="text-xs text-slate-400">System capability probe unavailable.</div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-4 gap-3 text-xs">
            <div className="p-3 rounded-lg bg-[#080D16] border border-slate-800 space-y-1">
              <div className="text-[10px] uppercase tracking-wider text-slate-500 font-semibold">Compute Device</div>
              <div className="font-semibold text-slate-100 truncate">{caps.hardware.device_name}</div>
              <div className="text-[11px] font-mono text-slate-400">
                {caps.hardware.cuda_available
                  ? `${caps.hardware.vram_total_gb} GB VRAM • runtime cap ${
                      caps.hardware.effective_vram_cap_gb ?? caps.hardware.configured_vram_cap_gb
                    } GB`
                  : 'CPU Fallback'}
              </div>
              {caps.hardware.profile_label && (
                <div className="text-[10px] text-emerald-400/90 truncate">
                  Profile: {caps.hardware.profile_label}
                </div>
              )}
            </div>

            <div className="p-3 rounded-lg bg-[#080D16] border border-slate-800 space-y-1">
              <div className="text-[10px] uppercase tracking-wider text-slate-500 font-semibold">
                Effective Detector ({caps.effective_runtime?.detector_backend ?? caps.configured_defaults.detector_backend})
              </div>
              <div className="flex items-center gap-1.5 font-semibold text-slate-200">
                {(Boolean(caps.effective_runtime?.detector_model_path) || caps.configured_defaults.player_model_exists) ? (
                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                ) : (
                  <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                )}
                <span className="truncate font-mono text-[11px]" title={caps.effective_runtime?.detector_model_path ?? caps.configured_defaults.player_model_path}>
                  {caps.effective_runtime?.detector_model_path ?? caps.configured_defaults.player_model_path}
                </span>
              </div>
              <div className="text-[11px] text-slate-400">
                {(Boolean(caps.effective_runtime?.detector_model_path) || caps.configured_defaults.player_model_exists)
                  ? `Verified runtime checkpoint${
                      caps.configured_defaults.active_for_web_jobs === false && !caps.configured_defaults.player_model_exists
                        ? ' (CLI legacy default inactive)'
                        : ''
                    }`
                  : 'Detector checkpoint missing locally'}
              </div>
            </div>

            <div className="p-3 rounded-lg bg-[#080D16] border border-slate-800 space-y-1">
              <div className="text-[10px] uppercase tracking-wider text-slate-500 font-semibold">
                Effective Re-ID ({caps.effective_runtime?.reid_backend ?? caps.configured_defaults.reid_backend})
              </div>
              <div className="flex items-center gap-1.5 font-semibold text-slate-200">
                {(Boolean(caps.effective_runtime?.reid_model_path) || caps.configured_defaults.reid_model_exists) ? (
                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                ) : (
                  <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                )}
                <span className="truncate font-mono text-[11px]" title={caps.effective_runtime?.reid_model_path ?? caps.configured_defaults.reid_model_path}>
                  {caps.effective_runtime?.reid_model_path ?? caps.configured_defaults.reid_model_path}
                </span>
              </div>
              <div className="text-[11px] text-slate-400">
                {caps.confirmed_local_weights.length} verified checkpoint(s) found on disk
              </div>
            </div>

            <div
              className={`p-3 rounded-lg bg-[#080D16] border space-y-1 ${
                caps.execution_status.api_job_execution_connected
                  ? 'border-emerald-900/50'
                  : 'border-amber-900/40'
              }`}
            >
              <div
                className={`text-[10px] uppercase tracking-wider font-semibold ${
                  caps.execution_status.api_job_execution_connected ? 'text-emerald-400' : 'text-amber-400'
                }`}
              >
                API Job Runner Status
              </div>
              <div className="font-semibold text-slate-100">
                {caps.execution_status.api_job_execution_connected ? 'Connected' : 'Metadata Queue Only'}
              </div>
              <div className="text-[11px] text-slate-400">
                {caps.execution_status.api_job_execution_connected
                  ? 'Single-GPU background worker active'
                  : 'Worker queue inactive'}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Main Content: Recent Matches + Activity Feed */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 rounded-xl bg-[#0C1320] border border-slate-800/90 p-5 space-y-4">
          <div className="flex items-center justify-between pb-2.5 border-b border-slate-800">
            <div>
              <h2 className="text-sm font-bold text-white uppercase tracking-wider">Recent Matches</h2>
              <p className="text-xs text-slate-400 mt-0.5">Open match hub, references, processing setup, or review</p>
            </div>
            <Link
              to="/matches"
              className="text-xs text-rose-400 hover:text-rose-300 font-medium inline-flex items-center gap-1 transition-colors"
            >
              <span>View All</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>

          {stats.recent_matches.length === 0 ? (
            <div className="py-14 text-center space-y-3">
              <Trophy className="w-8 h-8 text-slate-600 mx-auto" />
              <div className="text-sm font-semibold text-slate-300">No matches have been created yet.</div>
              <p className="text-xs text-slate-500 max-w-sm mx-auto">
                Create your first football match with competition format and identification conditions to start organizing assets.
              </p>
              <Link
                to="/matches/new"
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-rose-600 hover:bg-rose-500 text-white text-xs font-semibold transition-colors"
              >
                <Plus className="w-3.5 h-3.5" />
                <span>Create Match</span>
              </Link>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400 uppercase tracking-wider text-[10px]">
                    <th className="pb-2.5 font-semibold">Match</th>
                    <th className="pb-2.5 font-semibold">Format &amp; Conditions</th>
                    <th className="pb-2.5 font-semibold">Status</th>
                    <th className="pb-2.5 font-semibold text-right">Workspace</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {stats.recent_matches.map((match) => (
                    <tr key={match.match_id} className="hover:bg-slate-900/40 transition-colors">
                      <td className="py-3 pr-4">
                        <Link
                          to={`/matches/${match.match_id}`}
                          onClick={() => setActiveMatchId(match.match_id)}
                          className="font-semibold text-slate-100 hover:text-rose-400 transition-colors block"
                        >
                          {match.name}
                        </Link>
                        <div className="text-[11px] text-slate-400 flex items-center gap-2 mt-0.5">
                          <span className="inline-flex items-center gap-1">
                            <Calendar className="w-3 h-3 text-slate-500" />
                            {match.match_date}
                          </span>
                          <span>•</span>
                          <span>
                            {match.team_a} vs {match.team_b}
                          </span>
                        </div>
                      </td>
                      <td className="py-3 pr-4">
                        <div className="text-slate-200 font-medium">{match.competition_format}</div>
                        <div className="text-[11px] text-slate-400 mt-0.5">
                          {match.player_identification_conditions || match.identification_conditions}
                        </div>
                      </td>
                      <td className="py-3 pr-4">
                        <StatusBadge status={match.status} />
                      </td>
                      <td className="py-3 text-right space-x-1.5 whitespace-nowrap">
                        <Link
                          to={`/matches/${match.match_id}/processing`}
                          onClick={() => setActiveMatchId(match.match_id)}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium transition-colors"
                        >
                          <Eye className="w-3 h-3" />
                          <span>Setup</span>
                        </Link>
                        <Link
                          to={`/matches/${match.match_id}/review`}
                          onClick={() => setActiveMatchId(match.match_id)}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-rose-950/60 hover:bg-rose-900/80 text-rose-300 border border-rose-800/40 text-xs font-medium transition-colors"
                        >
                          <UserCheck className="w-3 h-3" />
                          <span>Review</span>
                        </Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Activity Feed */}
        <div className="rounded-xl bg-[#0C1320] border border-slate-800/90 p-5 space-y-4">
          <div className="flex items-center justify-between pb-2.5 border-b border-slate-800">
            <div>
              <h2 className="text-sm font-bold text-white uppercase tracking-wider">Processing Activity</h2>
              <p className="text-xs text-slate-400 mt-0.5">Persisted job queue &amp; human review events</p>
            </div>
            <Activity className="w-4 h-4 text-slate-500" />
          </div>

          {stats.recent_activity.length === 0 ? (
            <div className="py-14 text-center space-y-2">
              <Clock className="w-6 h-6 text-slate-600 mx-auto" />
              <div className="text-xs font-medium text-slate-400">No recent activity.</div>
              <p className="text-[11px] text-slate-500">
                Pipeline job submissions and identity verification events will appear here.
              </p>
            </div>
          ) : (
            <div className="space-y-3">
              {stats.recent_activity.map((act) => (
                <div key={act.id} className="p-3 rounded-lg bg-[#080D16] border border-slate-800 space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-slate-200 truncate">{act.title}</span>
                    <StatusBadge status={act.status} />
                  </div>
                  <div className="text-[11px] text-slate-400 font-mono truncate">
                    Match: <span className="text-slate-300">{act.match_id}</span>
                  </div>
                  <div className="flex items-center justify-between text-[11px] text-slate-400">
                    <span className="truncate">{act.current_stage || act.details || 'Recorded'}</span>
                    <span className="font-mono text-[10px] shrink-0 ml-2">
                      {formatIsoTimestamp(act.timestamp)}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

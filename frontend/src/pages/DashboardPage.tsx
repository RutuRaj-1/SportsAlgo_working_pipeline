// frontend/src/pages/DashboardPage.tsx
import React, { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Trophy,
  Activity,
  Layers,
  UserCheck,
  Plus,
  ArrowRight,
  Clock,
  ShieldAlert,
  Play,
  CheckCircle2,
  Calendar,
  Eye
} from 'lucide-react'
import { api } from '../services/api'
import { useMatchStore } from '../store/useMatchStore'
import type { DashboardStats } from '../types'

export const DashboardPage: React.FC = () => {
  const [stats, setStats] = useState<DashboardStats | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const { setActiveMatchId } = useMatchStore()

  useEffect(() => {
    api.getDashboardStats()
      .then((data: DashboardStats) => {
        setStats(data)
        setLoading(false)
      })
      .catch((err: any) => {
        setError(err.message)
        setLoading(false)
      })
  }, [])

  if (loading) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[50vh] text-slate-400 gap-3">
        <div className="w-8 h-8 border-2 border-rose-500 border-t-transparent rounded-full animate-spin" />
        <span className="text-xs font-mono">Loading SportsAlgo Analytics Dashboard...</span>
      </div>
    )
  }

  if (error || !stats) {
    return (
      <div className="p-6 rounded-lg bg-red-950/20 border border-red-900/50 text-red-300 text-sm">
        <div className="font-semibold mb-1">Failed to connect to SportsAlgo backend</div>
        <div>{error || 'Unable to retrieve statistics.'}</div>
      </div>
    )
  }

  return (
    <div className="space-y-8">
      {/* Page Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-2 border-b border-slate-800">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white flex items-center gap-2.5">
            Match Intelligence & Identity Operations
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            Real-time football video processing, multi-cue tracking telemetry, and human-in-the-loop verification.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <Link
            to="/matches/new"
            className="inline-flex items-center gap-2 px-4 py-2 rounded bg-rose-600 hover:bg-rose-500 text-white font-medium text-xs tracking-wide shadow-sm shadow-rose-950 transition-colors"
          >
            <Plus className="w-4 h-4" />
            <span>Create New Match</span>
          </Link>
        </div>
      </div>

      {/* KPI Stats Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {/* Total Matches */}
        <div className="p-5 rounded-lg bg-[#0F1623] border border-slate-800/80 shadow-sm relative overflow-hidden">
          <div className="flex items-center justify-between text-slate-400">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">Total Matches</span>
            <Trophy className="w-4 h-4 text-slate-400" />
          </div>
          <div className="text-3xl font-extrabold text-white mt-3 font-mono">
            {stats.total_matches}
          </div>
          <div className="text-[11px] text-slate-400 mt-2 flex items-center gap-1.5">
            <span className="text-emerald-400 font-medium">Recorded</span> in platform inventory
          </div>
          <div className="absolute top-0 right-0 w-16 h-16 bg-blue-500/5 rounded-bl-full pointer-events-none" />
        </div>

        {/* Processing Jobs */}
        <div className="p-5 rounded-lg bg-[#0F1623] border border-slate-800/80 shadow-sm relative overflow-hidden">
          <div className="flex items-center justify-between text-slate-400">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">Active Pipelines</span>
            <Activity className="w-4 h-4 text-slate-400" />
          </div>
          <div className="text-3xl font-extrabold text-white mt-3 font-mono flex items-center gap-2">
            {stats.processing_jobs}
            {stats.processing_jobs > 0 && (
              <span className="text-xs px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 font-normal">Active</span>
            )}
          </div>
          <div className="text-[11px] text-slate-400 mt-2 flex items-center gap-1.5">
            <span>YOLO + Deep-EIoU workers</span>
          </div>
          <div className="absolute top-0 right-0 w-16 h-16 bg-amber-500/5 rounded-bl-full pointer-events-none" />
        </div>

        {/* Completed Analyses */}
        <div className="p-5 rounded-lg bg-[#0F1623] border border-slate-800/80 shadow-sm relative overflow-hidden">
          <div className="flex items-center justify-between text-slate-400">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">Completed Analyses</span>
            <Layers className="w-4 h-4 text-slate-400" />
          </div>
          <div className="text-3xl font-extrabold text-white mt-3 font-mono text-emerald-400">
            {stats.completed_analyses}
          </div>
          <div className="text-[11px] text-slate-400 mt-2 flex items-center gap-1.5">
            <span className="text-slate-300 font-mono">100%</span> tracklet emit complete
          </div>
          <div className="absolute top-0 right-0 w-16 h-16 bg-emerald-500/5 rounded-bl-full pointer-events-none" />
        </div>

        {/* Pending Identity Reviews */}
        <div className="p-5 rounded-lg bg-[#0F1623] border border-slate-800/80 shadow-sm relative overflow-hidden border-rose-950/40">
          <div className="flex items-center justify-between text-slate-400">
            <span className="text-xs font-semibold uppercase tracking-wider text-rose-400">Pending Reviews</span>
            <UserCheck className="w-4 h-4 text-rose-400" />
          </div>
          <div className="text-3xl font-extrabold text-white mt-3 font-mono text-rose-300">
            {stats.pending_identity_reviews}
          </div>
          <div className="text-[11px] text-slate-400 mt-2 flex items-center gap-1.5">
            <span className="text-rose-400 font-medium">Requires human validation</span>
          </div>
          <div className="absolute top-0 right-0 w-16 h-16 bg-rose-500/10 rounded-bl-full pointer-events-none" />
        </div>
      </div>

      {/* Main Grid: Recent Matches and Recent Activity */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Recent Matches Table (2 cols) */}
        <div className="lg:col-span-2 rounded-lg bg-[#0D131F] border border-slate-800 p-5 space-y-4">
          <div className="flex items-center justify-between pb-2 border-b border-slate-800">
            <div>
              <h2 className="text-sm font-bold text-white uppercase tracking-wider">Recent Matches</h2>
              <p className="text-xs text-slate-400 mt-0.5">Quick access to match workspace, analysis and reviews</p>
            </div>
            <Link
              to="/matches"
              className="text-xs text-rose-400 hover:text-rose-300 font-medium flex items-center gap-1 transition-colors"
            >
              <span>View All Matches</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>

          <div className="overflow-x-auto">
            {stats.recent_matches.length === 0 ? (
              <div className="py-12 text-center text-slate-400 space-y-3">
                <Trophy className="w-8 h-8 text-slate-600 mx-auto" />
                <div className="text-sm font-medium text-slate-300">No matches have been created yet.</div>
                <p className="text-xs text-slate-500 max-w-sm mx-auto">
                  Create a match with competition format, visual conditions, and video to begin analysis.
                </p>
                <Link
                  to="/matches/new"
                  className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded bg-rose-600 hover:bg-rose-500 text-white text-xs font-semibold shadow-sm transition-colors"
                >
                  <Plus className="w-3.5 h-3.5" />
                  <span>Create First Match</span>
                </Link>
              </div>
            ) : (
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400 uppercase tracking-wider text-[10px]">
                    <th className="pb-2.5 font-semibold">Match Details</th>
                    <th className="pb-2.5 font-semibold">Format & Conditions</th>
                    <th className="pb-2.5 font-semibold">Status</th>
                    <th className="pb-2.5 font-semibold text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {stats.recent_matches.map((match) => (
                    <tr key={match.match_id} className="hover:bg-slate-900/40 transition-colors group">
                      <td className="py-3 pr-4">
                        <div className="font-semibold text-slate-200 group-hover:text-white">{match.name}</div>
                        <div className="text-[11px] text-slate-400 flex items-center gap-2 mt-0.5">
                          <span className="flex items-center gap-1">
                            <Calendar className="w-3 h-3 text-slate-400" />
                            {match.match_date}
                          </span>
                          <span>•</span>
                          <span>{match.team_a} vs {match.team_b}</span>
                        </div>
                      </td>
                      <td className="py-3 pr-4">
                        <div className="text-slate-300 font-medium">{match.competition_format}</div>
                        <div className="text-[10px] text-slate-400 mt-0.5">{match.identification_conditions}</div>
                      </td>
                      <td className="py-3 pr-4">
                        <span className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-[11px] font-medium font-mono ${
                          match.status === 'completed'
                            ? 'bg-emerald-950/50 text-emerald-300 border border-emerald-800/50'
                            : match.status === 'processing'
                            ? 'bg-amber-950/50 text-amber-300 border border-amber-800/50 animate-pulse'
                            : 'bg-slate-800 text-slate-300'
                        }`}>
                          {match.status === 'completed' && <CheckCircle2 className="w-3 h-3 text-emerald-400" />}
                          {match.status}
                        </span>
                      </td>
                      <td className="py-3 text-right space-x-2">
                        <Link
                          to="/analysis"
                          onClick={() => setActiveMatchId(match.match_id)}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium transition-colors"
                        >
                          <Eye className="w-3 h-3" />
                          <span>Analysis</span>
                        </Link>
                        <Link
                          to="/review"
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
            )}
          </div>
        </div>

        {/* Recent Processing Activity Log (1 col) */}
        <div className="rounded-lg bg-[#0D131F] border border-slate-800 p-5 space-y-4">
          <div className="flex items-center justify-between pb-2 border-b border-slate-800">
            <div>
              <h2 className="text-sm font-bold text-white uppercase tracking-wider">Live Activity Feed</h2>
              <p className="text-xs text-slate-400 mt-0.5">Pipeline execution & identity verifications</p>
            </div>
            <Activity className="w-4 h-4 text-slate-400" />
          </div>

          <div className="space-y-3.5">
            {stats.recent_activity.length === 0 ? (
              <div className="py-12 text-center text-slate-400 space-y-2">
                <Clock className="w-6 h-6 text-slate-600 mx-auto" />
                <div className="text-xs text-slate-400 font-medium">No recent activity.</div>
                <p className="text-[11px] text-slate-500">Pipeline runs and verification events will appear here.</p>
              </div>
            ) : (
              stats.recent_activity.map((act: any) => (
                <div key={act.id} className="p-3 rounded bg-slate-900/60 border border-slate-800/80 space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-slate-200 flex items-center gap-1.5">
                      <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                      <span>{act.title}</span>
                    </span>
                    <span className="text-[10px] text-slate-400 flex items-center gap-1 font-mono">
                      <Clock className="w-3 h-3" />
                      {act.timestamp ? new Date(act.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : 'Recent'}
                    </span>
                  </div>
                  <div className="text-[11px] text-slate-400 font-medium truncate">
                    Match: <span className="text-slate-300 font-mono">{act.match_id}</span>
                  </div>
                  <div className="flex items-center justify-between text-[11px] text-slate-400">
                    <span>{act.current_stage || act.details || 'Event logged'}</span>
                    <span className="font-mono text-rose-400">{act.progress_pct ?? 100}%</span>
                  </div>
                </div>
              ))
            )}
          </div>

          <div className="pt-2 border-t border-slate-800/80">
            <Link
              to="/processing"
              className="w-full flex items-center justify-center gap-1.5 py-2 rounded bg-slate-800/60 hover:bg-slate-800 text-xs text-slate-300 font-medium transition-colors"
            >
              <span>Inspect Video Pipeline Logs</span>
              <ArrowRight className="w-3.5 h-3.5 text-slate-400" />
            </Link>
          </div>
        </div>
      </div>
    </div>
  )
}

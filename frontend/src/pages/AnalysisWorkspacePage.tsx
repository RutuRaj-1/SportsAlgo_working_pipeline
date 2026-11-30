// frontend/src/pages/AnalysisWorkspacePage.tsx
import React, { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Layers,
  Shield,
  UserCheck,
  Search,
  Filter,
  CheckCircle2,
  XCircle,
  AlertCircle,
  HelpCircle,
  Clock,
  Eye,
  Shirt,
  Sparkles,
  ChevronRight,
  TrendingUp,
  Cpu
} from 'lucide-react'
import { api } from '../services/api'
import { useMatchStore } from '../store/useMatchStore'
import type { AnalysisSummary, Tracklet, Match } from '../types'

export const AnalysisWorkspacePage: React.FC = () => {
  const { activeMatchId } = useMatchStore()
  const [match, setMatch] = useState<Match | null>(null)
  const [summary, setSummary] = useState<AnalysisSummary | null>(null)
  const [tracklets, setTracklets] = useState<Tracklet[]>([])
  const [selectedTracklet, setSelectedTracklet] = useState<Tracklet | null>(null)
  const [loading, setLoading] = useState(true)

  // Filters
  const [teamFilter, setTeamFilter] = useState('ALL')
  const [statusFilter, setStatusFilter] = useState('ALL')

  const loadData = async () => {
    if (!activeMatchId) return
    setLoading(true)
    try {
      const [m, s, tRes] = await Promise.all([
        api.getMatch(activeMatchId),
        api.getMatchAnalysis(activeMatchId),
        api.listMatchTracklets(activeMatchId, {
          team: teamFilter === 'ALL' ? undefined : teamFilter,
          review_status: statusFilter === 'ALL' ? undefined : statusFilter,
        }),
      ])
      setMatch(m)
      setSummary(s)
      const trackletList = tRes.tracklets || []
      setTracklets(trackletList)
      if (trackletList.length > 0 && !selectedTracklet) {
        setSelectedTracklet(trackletList[0])
      }
    } catch (err) {
      console.error(err)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadData()
  }, [activeMatchId, teamFilter, statusFilter])

  if (!loading && !summary && tracklets.length === 0) {
    return (
      <div className="space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-2 border-b border-slate-800">
          <div>
            <h1 className="text-2xl font-bold tracking-tight text-white flex items-center gap-2.5">
              <Layers className="w-6 h-6 text-rose-500" />
              <span>Analysis Workspace</span>
            </h1>
            <p className="text-xs text-slate-400 mt-1">
              Inspection workspace for Deep-EIoU tracklets, Swin6 appearance representations, and AI-proposed candidate evidence.
            </p>
          </div>
        </div>

        <div className="py-20 text-center bg-[#0D131F] border border-slate-800 rounded-xl space-y-4">
          <Layers className="w-12 h-12 text-slate-600 mx-auto" />
          <h2 className="text-base font-semibold text-slate-200">No analysis results are available for this match.</h2>
          <p className="text-xs text-slate-400 max-w-md mx-auto">
            This match has not been processed through the computer vision pipeline yet. Upload a match video and initiate a pipeline job to generate tracklets and appearance representations.
          </p>
          <div className="pt-2">
            <Link
              to="/processing"
              className="inline-flex items-center gap-2 px-4 py-2 rounded bg-rose-600 hover:bg-rose-500 text-white font-semibold text-xs tracking-wide uppercase transition-colors shadow-sm"
            >
              <span>Go to Video Processing</span>
            </Link>
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-2 border-b border-slate-800">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white flex items-center gap-2.5">
            <Layers className="w-6 h-6 text-rose-500" />
            <span>Analysis Workspace</span>
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            Inspection workspace for Deep-EIoU tracklets, Swin6 appearance representations, and AI-proposed candidate evidence.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <Link
            to="/review"
            className="inline-flex items-center gap-2 px-4 py-2 rounded bg-rose-600 hover:bg-rose-500 text-white font-medium text-xs tracking-wide shadow-sm shadow-rose-950 transition-colors"
          >
            <UserCheck className="w-4 h-4" />
            <span>Open Human Identity Review</span>
          </Link>
        </div>
      </div>

      {/* Summary KPI Strip */}
      {summary && (
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
          <div className="p-3.5 rounded-lg bg-[#0F1623] border border-slate-800 space-y-1">
            <span className="text-[10px] uppercase font-bold text-slate-400 tracking-wider">Frames Analyzed</span>
            <div className="text-xl font-extrabold text-white font-mono">{summary.total_frames.toLocaleString()}</div>
            <div className="text-[10px] text-slate-400 font-mono">{summary.video_resolution} @ {summary.fps}fps</div>
          </div>

          <div className="p-3.5 rounded-lg bg-[#0F1623] border border-slate-800 space-y-1">
            <span className="text-[10px] uppercase font-bold text-slate-400 tracking-wider">Raw Detections</span>
            <div className="text-xl font-extrabold text-white font-mono">{summary.total_detections.toLocaleString()}</div>
            <div className="text-[10px] text-slate-400">Stage 1 YOLO</div>
          </div>

          <div className="p-3.5 rounded-lg bg-[#0F1623] border border-slate-800 space-y-1">
            <span className="text-[10px] uppercase font-bold text-rose-400 tracking-wider">Valid Swin6 Embeds</span>
            <div className="text-xl font-extrabold text-rose-400 font-mono">
              {summary.valid_embeddings_count.toLocaleString()}
            </div>
            <div className="text-[10px] text-slate-400 font-mono">
              {summary.valid_embeddings_pct}% (&ge;96px gate)
            </div>
          </div>

          <div className="p-3.5 rounded-lg bg-[#0F1623] border border-slate-800 space-y-1">
            <span className="text-[10px] uppercase font-bold text-slate-400 tracking-wider">Skipped Crops</span>
            <div className="text-xl font-extrabold text-slate-300 font-mono">
              {summary.skipped_low_res_crops_count.toLocaleString()}
            </div>
            <div className="text-[10px] text-slate-400">&lt;96px (Distant scale)</div>
          </div>

          <div className="p-3.5 rounded-lg bg-[#0F1623] border border-slate-800 space-y-1">
            <span className="text-[10px] uppercase font-bold text-emerald-400 tracking-wider">Persistent Tracks</span>
            <div className="text-xl font-extrabold text-emerald-400 font-mono">{summary.total_tracklets}</div>
            <div className="text-[10px] text-slate-400 font-mono">Avg {summary.mean_track_length_frames} fr</div>
          </div>

          <div className="p-3.5 rounded-lg bg-[#0F1623] border border-slate-800 space-y-1">
            <span className="text-[10px] uppercase font-bold text-amber-400 tracking-wider">Identity Review</span>
            <div className="text-xl font-extrabold text-amber-400 font-mono">
              {summary.reviews.confirmed} / {summary.reviews.confirmed + summary.reviews.pending}
            </div>
            <div className="text-[10px] text-slate-400">{summary.reviews.pending} pending sign-off</div>
          </div>
        </div>
      )}

      {/* Main Dual-Pane: Tracklet Table on Left, Detailed Telemetry on Right */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Tracklet Table (7 cols) */}
        <div className="lg:col-span-7 rounded-lg bg-[#0D131F] border border-slate-800 p-4 space-y-3 flex flex-col justify-between">
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3 pb-2 border-b border-slate-800">
              <div className="flex items-center gap-2">
                <span className="text-xs font-bold text-white uppercase tracking-wider">
                  Emitted Tracklets ({tracklets.length})
                </span>
              </div>

              {/* Filters */}
              <div className="flex items-center gap-3">
                {match && (
                  <select
                    value={teamFilter}
                    onChange={(e) => setTeamFilter(e.target.value)}
                    className="px-2 py-1 rounded bg-slate-900 border border-slate-700 text-xs text-slate-200"
                  >
                    <option value="ALL">All Teams</option>
                    <option value={match.team_a}>{match.team_a}</option>
                    <option value={match.team_b}>{match.team_b}</option>
                  </select>
                )}

                <select
                  value={statusFilter}
                  onChange={(e) => setStatusFilter(e.target.value)}
                  className="px-2 py-1 rounded bg-slate-900 border border-slate-700 text-xs text-slate-200"
                >
                  <option value="ALL">All Review Statuses</option>
                  <option value="pending">Pending</option>
                  <option value="confirm">Confirmed</option>
                  <option value="reject">Rejected</option>
                  <option value="unresolved">Unresolved</option>
                </select>
              </div>
            </div>

            {/* Tracklet Rows */}
            <div className="space-y-2 max-h-[560px] overflow-y-auto pr-1">
              {tracklets.map((t) => {
                const isSelected = selectedTracklet?.track_id === t.track_id
                const topCandidate = t.candidates.length > 0 ? t.candidates[0] : null
                if (!loading && !summary && tracklets.length === 0) {
    return (
      <div className="space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-2 border-b border-slate-800">
          <div>
            <h1 className="text-2xl font-bold tracking-tight text-white flex items-center gap-2.5">
              <Layers className="w-6 h-6 text-rose-500" />
              <span>Analysis Workspace</span>
            </h1>
            <p className="text-xs text-slate-400 mt-1">
              Inspection workspace for Deep-EIoU tracklets, Swin6 appearance representations, and AI-proposed candidate evidence.
            </p>
          </div>
        </div>

        <div className="py-20 text-center bg-[#0D131F] border border-slate-800 rounded-xl space-y-4">
          <Layers className="w-12 h-12 text-slate-600 mx-auto" />
          <h2 className="text-base font-semibold text-slate-200">No analysis results are available for this match.</h2>
          <p className="text-xs text-slate-400 max-w-md mx-auto">
            This match has not been processed through the computer vision pipeline yet. Upload a match video and initiate a pipeline job to generate tracklets and appearance representations.
          </p>
          <div className="pt-2">
            <Link
              to="/processing"
              className="inline-flex items-center gap-2 px-4 py-2 rounded bg-rose-600 hover:bg-rose-500 text-white font-semibold text-xs tracking-wide uppercase transition-colors shadow-sm"
            >
              <span>Go to Video Processing</span>
            </Link>
          </div>
        </div>
      </div>
    )
  }

  return (
                  <div
                    key={t.track_id}
                    onClick={() => setSelectedTracklet(t)}
                    className={`p-3 rounded-lg border cursor-pointer transition-all ${
                      isSelected
                        ? 'bg-rose-950/20 border-rose-600/70 shadow-sm'
                        : 'bg-slate-900/60 border-slate-800/80 hover:border-slate-700'
                    }`}
                  >
                    <div className="flex items-center justify-between text-xs">
                      <div className="flex items-center gap-2">
                        <span className="font-bold text-white font-mono bg-slate-800 px-1.5 py-0.5 rounded text-[11px]">
                          #{t.track_id}
                        </span>
                        <span className="font-semibold text-slate-200">
                          {topCandidate ? topCandidate.name : 'Unassigned Tracklet'}
                        </span>
                        {t.detected_jersey_number && (
                          <span className="text-[10px] px-1.5 py-0.2 rounded bg-rose-950 text-rose-300 font-mono font-bold">
                            #{t.detected_jersey_number}
                          </span>
                        )}
                      </div>

                      <span className={`text-[10px] font-mono px-2 py-0.5 rounded font-medium ${
                        t.human_review_status === 'confirm'
                          ? 'bg-emerald-950 text-emerald-300 border border-emerald-800/60'
                          : t.human_review_status === 'reject'
                          ? 'bg-red-950 text-red-300 border border-red-800/60'
                          : 'bg-slate-800 text-slate-400'
                      }`}>
                        {t.human_review_status.toUpperCase()}
                      </span>
                    </div>

                    <div className="flex items-center justify-between text-[11px] text-slate-400 mt-2 font-mono">
                      <span>Frames: {t.start_frame}–{t.end_frame} ({t.duration_seconds}s)</span>
                      <span className={t.mean_crop_height >= 96 ? 'text-emerald-400' : 'text-slate-500'}>
                        Crop: {t.mean_crop_height.toFixed(0)}px ({t.embedding_quality})
                      </span>
                    </div>

                    {topCandidate && (
                      <div className="text-[11px] text-slate-300 mt-1 flex items-center justify-between">
                        <span className="truncate max-w-[200px] text-slate-400">Team: <strong className="text-slate-200">{t.candidate_team}</strong></span>
                        <span className="text-rose-400 font-semibold font-mono">
                          Confidence: {(topCandidate.confidence * 100).toFixed(0)}%
                        </span>
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          </div>
        </div>

        {/* Detailed Telemetry & Evidence Inspector on Right (5 cols) */}
        <div className="lg:col-span-5 rounded-lg bg-[#0D131F] border border-slate-800 p-5 space-y-4">
          <div className="pb-2 border-b border-slate-800 flex items-center justify-between">
            <h3 className="text-xs font-bold uppercase tracking-wider text-rose-400 flex items-center gap-1.5">
              <Shield className="w-4 h-4" />
              <span>Tracklet Telemetry & Evidence Breakdown</span>
            </h3>
            {selectedTracklet && (
              <span className="text-xs font-mono font-bold text-white bg-slate-900 px-2 py-0.5 rounded border border-slate-700">
                Track #{selectedTracklet.track_id}
              </span>
            )}
          </div>

          {selectedTracklet ? (
            <div className="space-y-4">
              {/* Representative Crop Box */}
              <div className="aspect-video bg-black/60 rounded-lg border border-slate-800 flex items-center justify-center p-4 relative overflow-hidden">
                <div className="text-center space-y-1.5">
                  <div className="w-12 h-12 rounded-full bg-slate-900 border border-slate-700 flex items-center justify-center mx-auto text-rose-400 font-bold font-mono">
                    {selectedTracklet.detected_jersey_number ? `#${selectedTracklet.detected_jersey_number}` : '#?'}
                  </div>
                  <div className="text-xs text-slate-200 font-semibold">
                    {selectedTracklet.candidates[0]?.name || 'Unknown Candidate'}
                  </div>
                  <div className="text-[10px] text-slate-400 font-mono">
                    Frames: {selectedTracklet.start_frame} &rarr; {selectedTracklet.end_frame} ({selectedTracklet.duration_frames} frames)
                  </div>
                </div>
                <div className="absolute top-2 left-2 text-[10px] px-1.5 py-0.5 rounded bg-slate-900/90 text-slate-300 border border-slate-800 font-mono">
                  Swin6: {selectedTracklet.embedding_quality}
                </div>
              </div>

              {/* Multimodal Candidate Evidence List */}
              <div className="space-y-2.5">
                <span className="text-[11px] font-bold uppercase tracking-wider text-slate-300 block">
                  AI Proposed Candidate Evidence
                </span>

                {selectedTracklet.candidates.map((cand, idx) => (
                  <div key={idx} className="p-3 rounded bg-slate-900/80 border border-slate-800 space-y-2 text-xs">
                    <div className="flex items-center justify-between">
                      <span className="font-bold text-white text-sm">{cand.name}</span>
                      <span className="text-rose-400 font-bold font-mono text-sm">
                        {(cand.confidence * 100).toFixed(1)}% Match
                      </span>
                    </div>

                    <div className="text-[11px] text-slate-400 font-mono flex items-center gap-3">
                      <span>Roster Jersey: #{cand.jersey}</span>
                      <span>•</span>
                      <span>Team: {cand.team}</span>
                    </div>

                    {/* Supporting Evidence */}
                    <div className="space-y-1 pt-1">
                      <span className="text-[10px] font-semibold text-emerald-400 uppercase tracking-wider block">
                        Supporting Evidence:
                      </span>
                      {cand.supporting_evidence.map((ev, i) => (
                        <div key={i} className="text-[11px] text-slate-300 flex items-start gap-1.5">
                          <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0 mt-0.5" />
                          <span>{ev}</span>
                        </div>
                      ))}
                    </div>

                    {/* Conflicting Evidence */}
                    {cand.conflicting_evidence.length > 0 && (
                      <div className="space-y-1 pt-1">
                        <span className="text-[10px] font-semibold text-red-400 uppercase tracking-wider block">
                          Conflicting Indicators:
                        </span>
                        {cand.conflicting_evidence.map((ev, i) => (
                          <div key={i} className="text-[11px] text-red-300 flex items-start gap-1.5">
                            <XCircle className="w-3.5 h-3.5 text-red-400 shrink-0 mt-0.5" />
                            <span>{ev}</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                ))}
              </div>

              {/* Action Button to Review */}
              <div className="pt-2 border-t border-slate-800">
                <Link
                  to="/review"
                  className="w-full flex items-center justify-center gap-2 py-2.5 rounded bg-rose-600 hover:bg-rose-500 text-white font-semibold text-xs tracking-wide transition-colors shadow-sm"
                >
                  <UserCheck className="w-4 h-4" />
                  <span>Verify Identity in Review Center &rarr;</span>
                </Link>
              </div>
            </div>
          ) : (
            <div className="py-12 text-center text-slate-400 text-xs">
              Select a tracklet from the left panel to inspect visual telemetry.
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

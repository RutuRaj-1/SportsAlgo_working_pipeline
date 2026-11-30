// frontend/src/pages/MatchDetailPage.tsx
import React from 'react'
import { useParams, Link } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  Trophy,
  Calendar,
  MapPin,
  Images,
  Layers,
  Shield,
  UserCheck,
  Video,
  Activity,
  ArrowRight,
  CheckCircle2,
  AlertCircle,
  Clock,
  Sparkles,
} from 'lucide-react'
import { fetchMatch } from '@/services/api'

export const MatchDetailPage: React.FC = () => {
  const { matchId } = useParams<{ matchId: string }>()

  const { data: match, isLoading, error } = useQuery({
    queryKey: ['match', matchId],
    queryFn: () => fetchMatch(matchId!),
    enabled: Boolean(matchId),
    refetchInterval: 5000,
  })

  if (isLoading) {
    return (
      <div className="flex items-center justify-center min-h-[400px]">
        <div className="w-8 h-8 border-2 border-rose-500 border-t-transparent rounded-full animate-spin"></div>
      </div>
    )
  }

  if (error || !match) {
    return (
      <div className="p-6 rounded-lg bg-red-950/40 border border-red-800 text-red-200">
        <h3 className="font-semibold text-base mb-1">Match not found</h3>
        <p className="text-sm text-red-300">{(error as Error)?.message || 'Match does not exist'}</p>
        <Link to="/matches" className="text-sm underline mt-3 inline-block">Back to Matches</Link>
      </div>
    )
  }

  const hubModules = [
    {
      title: 'Reference Image Library',
      description: 'Upload team squads, jersey front/back photos, training bibs, and player headshots.',
      path: `/matches/${matchId}/reference-library`,
      icon: Images,
      badge: `${match.reference_images_count || 0} Assets`,
      color: 'text-sky-400',
      bgColor: 'bg-sky-950/40',
      borderColor: 'border-sky-800/40',
    },
    {
      title: 'Video & Pipeline Processing',
      description: 'Upload match MP4 video, select CV pipeline (Deep-EIoU, Swin6, BoostTrack), and trigger GPU jobs.',
      path: `/matches/${matchId}/processing`,
      icon: Layers,
      badge: match.video_uploaded ? 'Video Ready' : 'Awaiting Video',
      color: 'text-amber-400',
      bgColor: 'bg-amber-950/40',
      borderColor: 'border-amber-800/40',
    },
    {
      title: 'Analysis Workspace',
      description: 'Inspect player tracklets, Swin6 appearance embedding quality (>=96px gate), and team separation.',
      path: `/matches/${matchId}/analysis`,
      icon: Shield,
      badge: match.status === 'completed' ? 'Analysis Ready' : 'Pending Run',
      color: 'text-emerald-400',
      bgColor: 'bg-emerald-950/40',
      borderColor: 'border-emerald-800/40',
    },
    {
      title: 'Human Identity Review',
      description: 'Multi-modal identity verification. Compare tracklet crops with reference images. Confirm, reject, or assign.',
      path: `/matches/${matchId}/review`,
      icon: UserCheck,
      badge: 'Interactive Review',
      color: 'text-rose-400',
      bgColor: 'bg-rose-950/40',
      borderColor: 'border-rose-800/40',
    },
  ]

  return (
    <div className="space-y-8 max-w-7xl mx-auto">
      {/* Match Header Card */}
      <div className="rounded-xl bg-gradient-to-r from-[#101726] to-[#162032] border border-[#1e293b] p-6 space-y-4 shadow-xl">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="space-y-1.5">
            <div className="flex items-center gap-2">
              <span className="px-2.5 py-0.5 rounded text-xs font-semibold bg-[#1e293b] text-slate-300 border border-slate-700">
                {match.competition_format}
              </span>
              <span className="font-mono text-xs text-slate-500">ID: {match.match_id}</span>
            </div>
            <h1 className="text-2xl font-bold text-white tracking-tight">{match.name}</h1>
            <div className="flex flex-wrap items-center gap-4 text-xs text-slate-300">
              <div className="flex items-center gap-1.5">
                <Calendar className="w-4 h-4 text-slate-500" />
                <span>{match.match_date}</span>
              </div>
              {match.venue && (
                <div className="flex items-center gap-1.5">
                  <MapPin className="w-4 h-4 text-slate-500" />
                  <span>{match.venue}</span>
                </div>
              )}
            </div>
          </div>

          <div className="flex items-center gap-3">
            <span
              className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium ${
                match.status === 'completed'
                  ? 'bg-emerald-950 text-emerald-400 border border-emerald-800'
                  : match.status === 'processing'
                  ? 'bg-amber-950 text-amber-400 border border-amber-800'
                  : 'bg-slate-800 text-slate-300 border border-slate-700'
              }`}
            >
              <span className={`w-2 h-2 rounded-full ${
                match.status === 'completed' ? 'bg-emerald-400' : match.status === 'processing' ? 'bg-amber-400 animate-pulse' : 'bg-slate-400'
              }`} />
              {match.status.toUpperCase()}
            </span>
          </div>
        </div>

        {/* Team Matchup & Conditions Bar */}
        <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-4 pt-4 border-t border-[#1e293b] text-xs">
          <div>
            <span className="text-slate-500 block">Team A</span>
            <span className="text-white font-semibold text-sm">{match.team_a}</span>
          </div>
          <div>
            <span className="text-slate-500 block">Team B</span>
            <span className="text-white font-semibold text-sm">{match.team_b}</span>
          </div>
          <div>
            <span className="text-slate-500 block">Kit Conditions</span>
            <span className="text-slate-200 font-medium">{match.identification_conditions}</span>
          </div>
          <div>
            <span className="text-slate-500 block">Jersey # Visibility</span>
            <span className="text-slate-200 font-medium">{match.jersey_number_visibility}</span>
          </div>
        </div>
      </div>

      {/* Primary Workflow Modules Grid */}
      <div className="space-y-4">
        <div>
          <h2 className="text-lg font-bold text-white tracking-tight">Analysis & Review Workflow Modules</h2>
          <p className="text-xs text-slate-400">Execute the end-to-end sports analytics lifecycle</p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {hubModules.map((mod) => (
            <Link
              key={mod.title}
              to={mod.path}
              className="p-6 rounded-xl bg-[#101726] border border-[#1e293b] hover:border-slate-500 transition-all flex flex-col justify-between group shadow-lg"
            >
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <div className={`p-3 rounded-xl ${mod.bgColor} ${mod.borderColor} border`}>
                    <mod.icon className={`w-6 h-6 ${mod.color}`} />
                  </div>
                  <span className="px-2.5 py-1 rounded text-xs font-semibold bg-[#162032] text-slate-300 border border-[#1e293b]">
                    {mod.badge}
                  </span>
                </div>
                <div>
                  <h3 className="text-base font-bold text-white group-hover:text-rose-400 transition-colors">
                    {mod.title}
                  </h3>
                  <p className="text-xs text-slate-400 mt-1 leading-relaxed">{mod.description}</p>
                </div>
              </div>

              <div className="pt-4 mt-4 border-t border-[#1e293b] flex items-center justify-between text-xs font-semibold text-slate-300 group-hover:text-white">
                <span>Open Interface</span>
                <ArrowRight className="w-4 h-4 group-hover:translate-x-1 transition-transform" />
              </div>
            </Link>
          ))}
        </div>
      </div>

      {/* Video & Attached Media Status */}
      <div className="rounded-xl bg-[#101726] border border-[#1e293b] p-6 space-y-4">
        <h3 className="text-sm font-semibold text-white tracking-tight flex items-center gap-2">
          <Video className="w-4 h-4 text-rose-400" />
          <span>Attached Media & Pipeline Execution Status</span>
        </h3>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
          <div className="p-4 rounded-lg bg-[#162032] border border-[#1e293b] space-y-1">
            <span className="text-slate-500 block">Video Source</span>
            <span className="font-semibold text-white truncate block">
              {match.video_filename || 'No video uploaded yet'}
            </span>
            <span className="text-[11px] text-slate-400 block font-mono">
              {match.video_size_mb ? `${match.video_size_mb} MB` : '0 MB'}
            </span>
          </div>

          <div className="p-4 rounded-lg bg-[#162032] border border-[#1e293b] space-y-1">
            <span className="text-slate-500 block">Current Pipeline</span>
            <span className="font-semibold text-white block">
              {match.current_pipeline === 'deep_eiou_swin6'
                ? 'Deep-EIoU + Swin6 BPBReID (Default)'
                : match.current_pipeline || 'Not assigned'}
            </span>
            <span className="text-[11px] text-emerald-400 block">Dual-cue geometric + appearance tracking</span>
          </div>

          <div className="p-4 rounded-lg bg-[#162032] border border-[#1e293b] space-y-1">
            <span className="text-slate-500 block">Reference Photo Library</span>
            <span className="font-semibold text-white block">{match.reference_images_count || 0} Images</span>
            <span className="text-[11px] text-slate-400 block">Used for multi-modal candidate verification</span>
          </div>
        </div>
      </div>
    </div>
  )
}

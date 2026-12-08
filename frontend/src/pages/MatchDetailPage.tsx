// frontend/src/pages/MatchDetailPage.tsx
import React, { useEffect, useState } from 'react'
import { useParams, Link, useNavigate } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  Calendar,
  MapPin,
  Images,
  Layers,
  Shield,
  UserCheck,
  Users,
  Video,
  ArrowRight,
  Trash2,
  ArrowLeft,
  Cpu,
  ScanSearch,
} from 'lucide-react'
import { deleteMatch, fetchMatch, fetchMatchJobs, fetchAnalysisSummary } from '@/services/api'
import { useMatchStore } from '@/store/useMatchStore'
import { StatusBadge } from '@/components/ui/StatusBadge'
import { ConfirmModal } from '@/components/ui/ConfirmModal'
import { formatDurationSeconds, formatIsoTimestamp } from '@/lib/utils'

export const MatchDetailPage: React.FC = () => {
  const { matchId } = useParams<{ matchId: string }>()
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const { setActiveMatchId, clearActiveMatch } = useMatchStore()
  const [confirmDeleteOpen, setConfirmDeleteOpen] = useState(false)

  useEffect(() => {
    if (matchId) setActiveMatchId(matchId)
  }, [matchId, setActiveMatchId])

  const { data: match, isLoading, error } = useQuery({
    queryKey: ['match', matchId],
    queryFn: () => fetchMatch(matchId!),
    enabled: Boolean(matchId),
  })

  const { data: jobs = [] } = useQuery({
    queryKey: ['match-jobs', matchId],
    queryFn: () => fetchMatchJobs(matchId!),
    enabled: Boolean(matchId),
  })

  const { data: analysisSummary } = useQuery({
    queryKey: ['analysis-summary', matchId],
    queryFn: () => fetchAnalysisSummary(matchId!),
    enabled: Boolean(matchId),
    retry: false,
  })

  const deleteMutation = useMutation({
    mutationFn: () => deleteMatch(matchId!),
    onSuccess: () => {
      clearActiveMatch()
      queryClient.invalidateQueries({ queryKey: ['matches'] })
      queryClient.invalidateQueries({ queryKey: ['dashboard-stats'] })
      navigate('/matches')
    },
  })

  if (isLoading) {
    return (
      <div className="flex items-center justify-center min-h-[400px]">
        <div className="w-8 h-8 border-2 border-rose-500 border-t-transparent rounded-full animate-spin" />
      </div>
    )
  }

  if (error || !match) {
    return (
      <div className="p-6 rounded-xl bg-red-950/30 border border-red-800/70 text-red-200 space-y-3">
        <h3 className="font-semibold text-base">Match not found</h3>
        <p className="text-xs text-red-300">{(error as Error)?.message || 'Match does not exist'}</p>
        <Link to="/matches" className="text-xs underline inline-block text-white">
          &larr; Back to Match Catalogue
        </Link>
      </div>
    )
  }

  const latestJob = jobs[0]

  const hubModules = [
    {
      title: 'Reference Image Library',
      description: 'Upload team photos, jersey kits, bibs, and player portraits (optional).',
      path: `/matches/${matchId}/reference-library`,
      icon: Images,
      badge: `${match.reference_images_count ?? 0} Asset(s)`,
      color: 'text-sky-400',
      bgColor: 'bg-sky-950/40',
      borderColor: 'border-sky-800/40',
    },
    {
      title: 'Input Intelligence & Readiness',
      description: 'Inspect video frames, verify reference assets, edit notes, and assess readiness.',
      path: `/matches/${matchId}/input-analysis`,
      icon: ScanSearch,
      badge: match.video_uploaded ? 'Pre-Check Ready' : 'Upload Video First',
      color: 'text-emerald-400',
      bgColor: 'bg-emerald-950/40',
      borderColor: 'border-emerald-800/40',
    },
    {
      title: 'Video & Processing Config',
      description: 'Attach match video, review 3-layer CV parameters, and queue job records.',
      path: `/matches/${matchId}/processing`,
      icon: Layers,
      badge: match.video_uploaded ? 'Video Ready' : 'Awaiting Video',
      color: 'text-amber-400',
      bgColor: 'bg-amber-950/40',
      borderColor: 'border-amber-800/40',
    },
    {
      title: 'Analysis Workspace',
      description: 'Inspect emitted Deep-EIoU tracklets, crop height gate coverage, and candidates.',
      path: `/matches/${matchId}/analysis`,
      icon: Shield,
      badge: analysisSummary ? 'Output Available' : 'No Output Yet',
      color: 'text-emerald-400',
      bgColor: 'bg-emerald-950/40',
      borderColor: 'border-emerald-800/40',
    },
    {
      title: 'Match Roster & Player Links',
      description: 'Register Team A/B players, optional jersey numbers, and link player reference photos.',
      path: `/matches/${matchId}/roster`,
      icon: Users,
      badge: 'Roster Management',
      color: 'text-emerald-400',
      bgColor: 'bg-emerald-950/40',
      borderColor: 'border-emerald-800/40',
    },
    {
      title: 'Human Identity Review',
      description: 'Verify AI-proposed candidates against references. Confirm, reject, or assign.',
      path: `/matches/${matchId}/review`,
      icon: UserCheck,
      badge: 'Human Adjudication',
      color: 'text-rose-400',
      bgColor: 'bg-rose-950/40',
      borderColor: 'border-rose-800/40',
    },
  ]

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
      {/* Header Banner */}
      <div className="rounded-xl bg-[#0C1320] border border-slate-800/90 p-6 space-y-5 shadow-xl">
        <div className="flex flex-col md:flex-row md:items-start justify-between gap-4">
          <div className="space-y-2">
            <div className="flex flex-wrap items-center gap-2">
              <Link
                to="/matches"
                className="inline-flex items-center gap-1 text-xs text-slate-400 hover:text-white mr-1"
              >
                <ArrowLeft className="w-3.5 h-3.5" />
                <span>Matches</span>
              </Link>
              <span className="px-2 py-0.5 rounded text-[11px] font-mono font-semibold bg-[#131D31] text-slate-200 border border-slate-700">
                {match.competition_format}
              </span>
              <span className="font-mono text-[11px] text-slate-400">ID: {match.match_id}</span>
            </div>
            <h1 className="text-2xl font-bold text-white tracking-tight">{match.name}</h1>
            <div className="flex flex-wrap items-center gap-4 text-xs text-slate-300">
              <span className="inline-flex items-center gap-1.5">
                <Calendar className="w-3.5 h-3.5 text-slate-500" />
                <span className="font-mono">{match.match_date}</span>
              </span>
              {match.venue && (
                <span className="inline-flex items-center gap-1.5">
                  <MapPin className="w-3.5 h-3.5 text-slate-500" />
                  <span>{match.venue}</span>
                </span>
              )}
              <span className="text-slate-500 font-mono text-[11px]">
                Created {formatIsoTimestamp(match.created_at)}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <StatusBadge status={match.status} />
            <button
              type="button"
              onClick={() => setConfirmDeleteOpen(true)}
              className="p-2 rounded-md bg-slate-900 hover:bg-red-950/60 border border-slate-800 hover:border-red-800/60 text-slate-400 hover:text-red-300 transition-colors"
              title="Delete match record"
            >
              <Trash2 className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Independent Classification & Teams Bar */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 pt-4 border-t border-slate-800 text-xs">
          <div>
            <span className="text-slate-500 block text-[10px] uppercase">Team A</span>
            <span className="text-white font-semibold text-sm">{match.team_a}</span>
          </div>
          <div>
            <span className="text-slate-500 block text-[10px] uppercase">Team B</span>
            <span className="text-white font-semibold text-sm">{match.team_b}</span>
          </div>
          <div>
            <span className="text-slate-500 block text-[10px] uppercase">Identification Conditions</span>
            <span className="text-slate-200 font-medium">{match.identification_conditions}</span>
          </div>
          <div>
            <span className="text-slate-500 block text-[10px] uppercase">Jersey # Visibility</span>
            <span className="text-slate-200 font-medium">{match.jersey_number_visibility}</span>
          </div>
        </div>
      </div>

      {/* Workflow Modules */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        {hubModules.map((mod) => (
          <Link
            key={mod.title}
            to={mod.path}
            className="p-5 rounded-xl bg-[#0C1320] border border-slate-800/90 hover:border-slate-600 transition-all flex flex-col justify-between group shadow-md"
          >
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <div className={`p-2.5 rounded-lg ${mod.bgColor} ${mod.borderColor} border`}>
                  <mod.icon className={`w-5 h-5 ${mod.color}`} />
                </div>
                <span className="px-2.5 py-0.5 rounded text-[11px] font-mono font-medium bg-[#131D31] text-slate-300 border border-slate-700/80">
                  {mod.badge}
                </span>
              </div>
              <div>
                <h3 className="text-sm font-bold text-white group-hover:text-rose-400 transition-colors">
                  {mod.title}
                </h3>
                <p className="text-xs text-slate-400 mt-1 leading-relaxed">{mod.description}</p>
              </div>
            </div>
            <div className="pt-4 mt-4 border-t border-slate-800/80 flex items-center justify-between text-xs font-semibold text-slate-300 group-hover:text-white">
              <span>Open Workspace</span>
              <ArrowRight className="w-4 h-4 group-hover:translate-x-1 transition-transform" />
            </div>
          </Link>
        ))}
      </div>

      {/* Real Attached Media & Processing History Summary */}
      <div className="rounded-xl bg-[#0C1320] border border-slate-800/90 p-5 space-y-4">
        <h3 className="text-xs font-bold uppercase tracking-wider text-white flex items-center gap-2">
          <Video className="w-4 h-4 text-rose-400" />
          <span>Persisted Media &amp; Processing State</span>
        </h3>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
          <div className="p-4 rounded-lg bg-[#080D16] border border-slate-800 space-y-1">
            <span className="text-slate-500 block text-[10px] uppercase">Match Video Source</span>
            <span className="font-semibold text-white truncate block">
              {match.video_filename || 'No video uploaded yet'}
            </span>
            <span className="text-[11px] text-slate-400 block font-mono">
              {match.video_uploaded
                ? [
                    match.video_size_mb !== null && match.video_size_mb !== undefined
                      ? `${match.video_size_mb} MB`
                      : 'Size unavailable',
                    match.video_frames ? `${match.video_frames.toLocaleString()} frames` : null,
                    match.video_duration_s ? formatDurationSeconds(match.video_duration_s) : null,
                  ]
                    .filter(Boolean)
                    .join(' • ')
                : 'Awaiting upload'}
            </span>
          </div>

          <div className="p-4 rounded-lg bg-[#080D16] border border-slate-800 space-y-1">
            <span className="text-slate-500 block text-[10px] uppercase">Processing History</span>
            <div className="flex items-center gap-2">
              <Cpu className="w-3.5 h-3.5 text-slate-400 shrink-0" />
              <span className="font-semibold text-white font-mono">{jobs.length} Job Record(s)</span>
            </div>
            <span className="text-[11px] text-slate-400 block truncate">
              {latestJob
                ? `Latest: ${latestJob.pipeline_name} (${latestJob.status})`
                : 'No processing jobs queued yet'}
            </span>
          </div>

          <div className="p-4 rounded-lg bg-[#080D16] border border-slate-800 space-y-1">
            <span className="text-slate-500 block text-[10px] uppercase">Reference Library Assets</span>
            <span className="font-semibold text-white block font-mono">
              {match.reference_images_count ?? 0} Image(s)
            </span>
            <span className="text-[11px] text-slate-400 block">
              Optional photos stored in backend gallery (not yet consumed by CV)
            </span>
          </div>
        </div>
      </div>

      <ConfirmModal
        open={confirmDeleteOpen}
        title="Delete Match Record?"
        description={`Moves '${match.name}' (${match.match_id}) workspace into the recoverable .trash archive. Uploaded media files are preserved in trash.`}
        confirmLabel="Delete Match"
        danger
        loading={deleteMutation.isPending}
        onConfirm={() => deleteMutation.mutate()}
        onCancel={() => setConfirmDeleteOpen(false)}
      />
    </div>
  )
}

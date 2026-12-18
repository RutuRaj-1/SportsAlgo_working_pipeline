// Phase 9A: independent evaluation (existing Phase 7 ground-truth annotation and Re-ID evaluation, unchanged).
// Ground truth stays blind to predictions; machine proposals and review decisions are never used as labels.
import React, { useEffect, useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { Scale } from 'lucide-react'
import { fetchMatch, fetchMatchJobs, fetchRoster } from '../services/api'
import type { Match, ProcessingJob, RosterManifest } from '../types'
import { useMatchStore } from '../store/useMatchStore'
import { GroundTruthAnnotationSection } from '../components/identity/GroundTruthAnnotationSection'
import { EvaluationDashboardSection } from '../components/identity/EvaluationDashboardSection'
import { EmptyState, Notice, ReviewerNameField } from '../components/common/ui'
import { cn } from '../lib/utils'

export const EvaluationPage: React.FC = () => {
  const { matchId: routeMatchId } = useParams<{ matchId: string }>()
  const { activeMatchId, setActiveMatch } = useMatchStore()
  const matchId = routeMatchId || activeMatchId
  const [params, setParams] = useSearchParams()
  const tab = params.get('tab') === 'results' ? 'results' : 'annotation'
  const [match, setMatch] = useState<Match | null>(null)
  const [jobs, setJobs] = useState<ProcessingJob[]>([])
  const [roster, setRoster] = useState<RosterManifest | null>(null)
  const [annotator, setAnnotator] = useState('')
  const jobId = params.get('job') || jobs[0]?.job_id || null

  useEffect(() => {
    if (!matchId) return
    fetchMatch(matchId).then((m) => { setMatch(m); setActiveMatch(m) }).catch(() => undefined)
    fetchMatchJobs(matchId).then((all) => setJobs(all.filter((j) => j.status === 'completed' && j.pipeline_id !== 'input_analysis'))).catch(() => setJobs([]))
    fetchRoster(matchId).then(setRoster).catch(() => setRoster(null))
  }, [matchId])

  if (!matchId) return <EmptyState title="No match selected"><Link className="underline" to="/matches">Choose a match</Link></EmptyState>
  const setJob = (id: string) => setParams((p) => { const n = new URLSearchParams(p); n.set('job', id); return n })
  return (
    <div className="space-y-4">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white flex items-center gap-2"><Scale className="w-5 h-5 text-rose-400" />Independent evaluation</h1>
          <p className="text-xs text-slate-400">{match?.name || matchId} · blind ground truth and frozen-dataset Re-ID evaluation</p>
        </div>
        <ReviewerNameField value={annotator} onChange={setAnnotator} compact />
      </header>
      <Notice tone="info">Real-match Re-ID accuracy: <strong>NOT_MEASURED</strong> until a frozen, independent ground-truth dataset is evaluated. Machine proposals and human review decisions are never used as ground-truth labels.</Notice>
      <div role="tablist" className="flex gap-1 border-b border-slate-800">
        {(['annotation', 'results'] as const).map((t) => (
          <button key={t} type="button" role="tab" aria-selected={tab === t}
            onClick={() => setParams((p) => { const n = new URLSearchParams(p); n.set('tab', t); return n })}
            className={cn('px-3 py-2 text-xs font-medium border-b-2', tab === t ? 'border-rose-500 text-white' : 'border-transparent text-slate-400 hover:text-white')}>
            {t === 'annotation' ? 'Ground-truth annotation (blind)' : 'Re-ID evaluation'}
          </button>
        ))}
      </div>
      {tab === 'annotation' ? (
        <GroundTruthAnnotationSection matchId={matchId} matchName={match?.name || 'Match'} jobId={jobId} completedJobs={jobs}
          roster={roster} annotatorId={annotator} onSelectJob={setJob} />
      ) : (
        <EvaluationDashboardSection matchId={matchId} matchName={match?.name || 'Match'} jobId={jobId} completedJobs={jobs} onSelectJob={setJob} />
      )}
    </div>
  )
}

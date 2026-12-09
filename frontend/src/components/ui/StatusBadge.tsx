// frontend/src/components/ui/StatusBadge.tsx
import React from 'react'
import { CheckCircle2, AlertTriangle, Clock, XCircle, Cpu, ShieldAlert } from 'lucide-react'
import { cn } from '@/lib/utils'

interface StatusBadgeProps {
  status: string
  className?: string
}

const STYLE_MAP: Record<string, string> = {
  completed: 'bg-emerald-950/70 text-emerald-300 border-emerald-800/60',
  confirm: 'bg-emerald-950/70 text-emerald-300 border-emerald-800/60',
  confirmed: 'bg-emerald-950/70 text-emerald-300 border-emerald-800/60',
  manually_assigned: 'bg-sky-950/70 text-sky-300 border-sky-800/60',
  candidate_available: 'bg-indigo-950/70 text-indigo-300 border-indigo-800/60',
  unreviewed: 'bg-slate-900 text-slate-300 border-slate-700',
  available: 'bg-emerald-950/70 text-emerald-300 border-emerald-800/60',
  ready: 'bg-sky-950/70 text-sky-300 border-sky-800/60',
  partially_ready: 'bg-amber-950/70 text-amber-300 border-amber-800/60',
  insufficient_information: 'bg-amber-950/60 text-amber-200 border-amber-700/60',
  needs_operator_review: 'bg-orange-950/70 text-orange-300 border-orange-800/60',
  blocked: 'bg-red-950/80 text-red-300 border-red-800/70',
  running: 'bg-amber-950/70 text-amber-300 border-amber-800/60',
  processing: 'bg-amber-950/70 text-amber-300 border-amber-800/60',
  experimental: 'bg-amber-950/70 text-amber-300 border-amber-800/60',
  queued: 'bg-slate-900 text-amber-300 border-amber-800/50',
  pending: 'bg-slate-900 text-slate-300 border-slate-700',
  unresolved: 'bg-amber-950/60 text-amber-300 border-amber-800/50',
  mark_unknown: 'bg-amber-950/60 text-amber-300 border-amber-800/50',
  unknown: 'bg-amber-950/60 text-amber-300 border-amber-800/50',
  defer: 'bg-slate-900 text-amber-200 border-slate-700',
  deferred: 'bg-slate-900 text-amber-200 border-slate-700',
  reassign: 'bg-sky-950/70 text-sky-300 border-sky-800/60',
  created: 'bg-slate-900 text-slate-300 border-slate-700',
  planned: 'bg-slate-900 text-slate-400 border-slate-700',
  failed: 'bg-red-950/70 text-red-300 border-red-800/60',
  reject: 'bg-rose-950/70 text-rose-300 border-rose-800/60',
  rejected: 'bg-rose-950/70 text-rose-300 border-rose-800/60',
  rejected_association: 'bg-rose-950/70 text-rose-300 border-rose-800/60',
  unavailable: 'bg-red-950/50 text-red-300 border-red-900/60',
  manual_assign: 'bg-sky-950/70 text-sky-300 border-sky-800/60',
  player_reappearance_candidate: 'bg-emerald-950/70 text-emerald-300 border-emerald-800/60',
  tracklet_reappearance_candidate: 'bg-sky-950/70 text-sky-300 border-sky-800/60',
  human_confirmed_association: 'bg-emerald-950/70 text-emerald-300 border-emerald-800/60',
  unresolved_identity: 'bg-slate-900 text-slate-300 border-slate-700',
  ineligible_evidence: 'bg-amber-950/70 text-amber-300 border-amber-800/60',
  healthy: 'bg-emerald-950/70 text-emerald-300 border-emerald-800/60',
  current: 'bg-emerald-950/70 text-emerald-300 border-emerald-800/60',
  stale: 'bg-amber-950/70 text-amber-300 border-amber-800/60',
  needs_rebuild: 'bg-amber-950/70 text-amber-300 border-amber-800/60',
  corrupt: 'bg-red-950/80 text-red-300 border-red-800/70',
  causal: 'bg-indigo-950/70 text-indigo-300 border-indigo-800/60',
  retrospective: 'bg-amber-950/70 text-amber-300 border-amber-800/60',
  all_zero_unavailable: 'bg-amber-950/70 text-amber-300 border-amber-800/60',
  draft: 'bg-amber-950/70 text-amber-300 border-amber-800/60',
  frozen: 'bg-sky-950/70 text-sky-300 border-sky-800/60',
  identified: 'bg-emerald-950/70 text-emerald-300 border-emerald-800/60',
  unannotated: 'bg-slate-900 text-slate-300 border-slate-700',
  ambiguous: 'bg-amber-950/70 text-amber-300 border-amber-800/60',
  insufficient_visual_evidence: 'bg-amber-950/70 text-amber-200 border-amber-800/60',
  contaminated_tracklet: 'bg-rose-950/70 text-rose-300 border-rose-800/60',
  not_evaluable: 'bg-slate-900 text-slate-400 border-slate-700',
  evaluated: 'bg-emerald-950/70 text-emerald-300 border-emerald-800/60',
  insufficient_evaluation_data: 'bg-amber-950/60 text-amber-200 border-amber-800/60',
  insufficient_ground_truth: 'bg-amber-950/60 text-amber-200 border-amber-800/60',
  correct: 'bg-emerald-950/70 text-emerald-300 border-emerald-800/60',
  wrong_identity: 'bg-rose-950/70 text-rose-300 border-rose-800/60',
  unresolved_target: 'bg-slate-900 text-slate-300 border-slate-700',
  no_candidate: 'bg-slate-900 text-slate-400 border-slate-700',
}

export const StatusBadge: React.FC<StatusBadgeProps> = ({ status, className }) => {
  const key = (status || 'unknown').toLowerCase()
  const style = STYLE_MAP[key] || 'bg-slate-900 text-slate-300 border-slate-700'

  const renderIcon = () => {
    if (key === 'completed' || key === 'confirm' || key === 'available') {
      return <CheckCircle2 className="w-3 h-3 shrink-0" />
    }
    if (key === 'failed' || key === 'reject' || key === 'blocked') {
      return <XCircle className="w-3 h-3 shrink-0" />
    }
    if (key === 'unavailable') {
      return <ShieldAlert className="w-3 h-3 shrink-0" />
    }
    if (key === 'running' || key === 'processing') {
      return <Cpu className="w-3 h-3 shrink-0 animate-pulse" />
    }
    if (key === 'queued' || key === 'pending' || key === 'unresolved') {
      return <Clock className="w-3 h-3 shrink-0" />
    }
    if (
      key === 'experimental' ||
      key === 'partially_ready' ||
      key === 'insufficient_information' ||
      key === 'needs_operator_review'
    ) {
      return <AlertTriangle className="w-3 h-3 shrink-0" />
    }
    return null
  }

  return (
    <span
      className={cn(
        'inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-md border text-[11px] font-medium font-mono tracking-tight uppercase',
        style,
        className
      )}
    >
      {renderIcon()}
      <span>{status}</span>
    </span>
  )
}

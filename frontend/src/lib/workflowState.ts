// Phase 9A: interpretation of the Phase 8B workflow status view. Every value shown comes from backend fields;
// percentages are shown only when the backend reports a child progress value, never from timers.
import type { WorkflowStatusView, WorkflowStageView } from '../types'

export const WORKFLOW_STAGE_LABELS: Record<string, { label: string; description: string }> = {
  PREFLIGHT: { label: 'Preflight', description: 'Source video, models, storage and encoder checks' },
  INPUT_ANALYSIS: { label: 'Video preparation', description: 'Input analysis of the uploaded video' },
  CV_QUEUED: { label: 'CV queued', description: 'Waiting for the GPU / CV runner' },
  CV_RUNNING: { label: 'CV processing', description: 'Detection, tracking and Re-ID embeddings (Stages 1–9)' },
  TRACKLETS_READY: { label: 'Tracklets and media clock', description: 'Stage 9 tracklets and media-clock verification' },
  EVIDENCE_RUNNING: { label: 'Tracklet evidence', description: 'Frame-accurate evidence crops' },
  MEMORY_RUNNING: { label: 'Identity memory', description: 'Hierarchical identity memory preparation' },
  RECONCILIATION_RUNNING: { label: 'Reconciliation', description: 'Candidate reappearance relationships' },
  GROUPING_RUNNING: { label: 'Grouping proposals', description: 'Automatic machine proposal groups (shadow mode)' },
  PROPOSALS_READY: { label: 'Proposals ready', description: 'Proposal run published' },
  PREVIEW_RENDERING: { label: 'Annotated video', description: 'Optional PROPOSED preview render' },
  COMPLETED: { label: 'Completed', description: 'Ready for optional human review' },
}

export type StageDisplayStatus =
  | 'NOT_STARTED'
  | 'WAITING'
  | 'QUEUED'
  | 'RUNNING'
  | 'COMPLETED'
  | 'REUSED'
  | 'FAILED'
  | 'INTERRUPTED'
  | 'STALE'
  | 'CANCELLED'

export interface StageDisplay {
  stage: string
  label: string
  description: string
  status: StageDisplayStatus
  /** Backend child progress (0–100) only; null means indeterminate. */
  progressPct: number | null
  indeterminate: boolean
  detail: string | null
  elapsedSeconds: number | null
  childJobId: string | null
}

const TERMINAL = new Set(['COMPLETED', 'FAILED', 'CANCELLED', 'RECOVERY_REQUIRED'])

export function isWorkflowTerminal(status: string | null | undefined): boolean {
  return TERMINAL.has(String(status || '').toUpperCase())
}

function seconds(from?: unknown, to?: unknown): number | null {
  if (typeof from !== 'string') return null
  const a = Date.parse(from)
  const b = typeof to === 'string' ? Date.parse(to) : NaN
  if (!Number.isFinite(a) || !Number.isFinite(b) || b < a) return null
  return Math.round((b - a) / 100) / 10
}

/** Stage status from the backend stage entry plus the workflow-level status. `nowIso` makes elapsed time testable. */
export function stageDisplay(wf: WorkflowStatusView, stage: WorkflowStageView, nowIso: string): StageDisplay {
  const meta = WORKFLOW_STAGE_LABELS[stage.stage] ?? { label: stage.stage, description: '' }
  const raw = String(stage.status || 'PENDING').toUpperCase()
  const wfStatus = String(wf.status || '').toUpperCase()
  const current = wf.stage === stage.stage
  const outcome = typeof stage.outcome === 'string' ? stage.outcome : null
  const childStage = typeof stage.child_stage === 'string' ? stage.child_stage : null
  const pct = typeof stage.child_progress_pct === 'number' && Number.isFinite(stage.child_progress_pct)
    ? Math.max(0, Math.min(100, stage.child_progress_pct))
    : null
  let status: StageDisplayStatus
  if (raw === 'COMPLETED') status = 'COMPLETED'
  else if (raw === 'SKIPPED') status = 'REUSED'
  else if (raw === 'FAILED') status = wfStatus === 'RECOVERY_REQUIRED' ? 'INTERRUPTED' : 'FAILED'
  else if (raw === 'RUNNING') {
    if (wfStatus === 'CANCELLED') status = 'CANCELLED'
    else if (wfStatus === 'RECOVERY_REQUIRED') status = 'INTERRUPTED'
    else if (pct === null && childStage && /queue|waiting/i.test(childStage)) status = 'QUEUED'
    else status = 'RUNNING'
  } else if (current && wfStatus === 'CANCELLED') status = 'CANCELLED'
  else if (current && wfStatus === 'RUNNING') status = 'WAITING'
  else status = 'NOT_STARTED'
  if (wfStatus === 'COMPLETED' && wf.outputs_freshness === 'STALE'
      && (stage.stage === 'GROUPING_RUNNING' || stage.stage === 'PROPOSALS_READY' || stage.stage === 'PREVIEW_RENDERING')
      && (status === 'COMPLETED' || status === 'REUSED')) {
    status = 'STALE'
  }
  const elapsed = typeof stage.duration_seconds === 'number'
    ? (stage.duration_seconds as number)
    : status === 'RUNNING' || status === 'QUEUED'
      ? seconds(stage.started_at, nowIso)
      : seconds(stage.started_at, stage.completed_at)
  const running = status === 'RUNNING' || status === 'QUEUED' || status === 'WAITING'
  return {
    stage: stage.stage,
    label: meta.label,
    description: meta.description,
    status,
    progressPct: running ? pct : status === 'COMPLETED' || status === 'REUSED' ? 100 : null,
    indeterminate: running && pct === null,
    detail: childStage || outcome || (typeof stage.progress === 'string' ? stage.progress : null),
    elapsedSeconds: elapsed,
    childJobId: typeof stage.child_job_id === 'string' ? stage.child_job_id : null,
  }
}

export function workflowStages(wf: WorkflowStatusView, nowIso: string): StageDisplay[] {
  return (wf.stages || []).map((s) => stageDisplay(wf, s, nowIso))
}

export interface WorkflowActions {
  canRetry: boolean
  canCancel: boolean
  retryReason: string | null
}

export function workflowActions(wf: WorkflowStatusView | null): WorkflowActions {
  if (!wf) return { canRetry: false, canCancel: false, retryReason: null }
  const status = String(wf.status).toUpperCase()
  const retryable = ['FAILED', 'RECOVERY_REQUIRED', 'CANCELLED'].includes(status)
  return {
    canRetry: retryable && Boolean(wf.retry_eligible),
    canCancel: status === 'RUNNING',
    retryReason: retryable && !wf.retry_eligible
      ? (wf.failure?.message || wf.failure?.code || 'This failure needs an operator fix before retrying.')
      : null,
  }
}

export function workflowElapsedSeconds(wf: WorkflowStatusView, nowIso: string): number | null {
  const end = isWorkflowTerminal(wf.status) ? (wf.updated_at as string | undefined) : nowIso
  return seconds(wf.created_at, end)
}

// -------------------------------------------------------------------------------------------------------------
// Processing profiles (Phase 8B definitions; APPEARANCE_ONLY + CONSERVATIVE is the default)
// -------------------------------------------------------------------------------------------------------------
export type ProcessingProfile =
  | 'RAW_TRACKING'
  | 'APPEARANCE_ONLY'
  | 'EXPERIMENTAL_MULTICUE'
  | 'EXPERIMENTAL_MULTICUE_HISTORICAL'
  | 'ASSISTED_IDENTITY_PROCESSING'

export const PROCESSING_PROFILES: Array<{ id: ProcessingProfile; label: string; experimental: boolean; description: string }> = [
  {
    id: 'APPEARANCE_ONLY',
    label: 'Appearance only',
    experimental: false,
    description: 'Default. Groups tracklets from Re-ID appearance similarity within the recent window (≤ 30 s gaps).',
  },
  {
    id: 'EXPERIMENTAL_MULTICUE',
    label: 'Multi-cue (experimental)',
    experimental: true,
    description: 'Adds temporal, spatial, motion, boundary and scale cues. Camera, team and jersey cues are unavailable. Weights are uncalibrated.',
  },
  {
    id: 'EXPERIMENTAL_MULTICUE_HISTORICAL',
    label: 'Multi-cue + historical retrieval (experimental)',
    experimental: true,
    description: 'Also considers longer gaps (30–300 s). Historical links are not a guarantee of identity continuity; more associations can increase false-merge risk.',
  },
  {
    id: 'ASSISTED_IDENTITY_PROCESSING',
    label: 'Assisted (respects human decisions)',
    experimental: false,
    description: 'Keeps existing human-linked identities fixed and proposes extensions. Becomes stale when human decisions change.',
  },
  {
    id: 'RAW_TRACKING',
    label: 'Tracking only',
    experimental: false,
    description: 'Tracking and an optional RAW video; no identity stages and no proposals.',
  },
]

export const GROUPING_PROFILES: Array<{ id: 'CONSERVATIVE' | 'EXPLORATORY'; label: string; description: string }> = [
  { id: 'CONSERVATIVE', label: 'Conservative (default)', description: 'Abstains more; fewer, safer proposals.' },
  { id: 'EXPLORATORY', label: 'Exploratory', description: 'Lower thresholds; more proposals and more to reject.' },
]

export interface WorkflowFormState {
  sourceJobId: string | null
  processingProfile: ProcessingProfile
  groupingProfile: 'CONSERVATIVE' | 'EXPLORATORY'
  renderEnabled: boolean
  renderScale: number
}

export const DEFAULT_WORKFLOW_FORM: WorkflowFormState = {
  sourceJobId: null,
  processingProfile: 'APPEARANCE_ONLY',
  groupingProfile: 'CONSERVATIVE',
  renderEnabled: true,
  renderScale: 1,
}

/** The exact POST /workflows body; only supported fields (no unrestricted experimental parameters). */
export function buildWorkflowRequest(form: WorkflowFormState): Record<string, unknown> {
  return {
    ...(form.sourceJobId ? { source_job_id: form.sourceJobId } : {}),
    processing_profile: form.processingProfile,
    grouping_profile: form.groupingProfile,
    render: { enabled: form.renderEnabled, scale: form.renderScale },
  }
}

const ACTIVE_WORKFLOW_KEY = 'sportsalgo-active-workflow'

/** Remember the workflow being watched per match so a browser refresh resumes polling (the backend is the truth). */
export function rememberActiveWorkflow(storage: Pick<Storage, 'getItem' | 'setItem' | 'removeItem'> | null,
                                       matchId: string, workflowId: string | null): void {
  if (!storage) return
  const raw = storage.getItem(ACTIVE_WORKFLOW_KEY)
  const all: Record<string, string> = raw ? safeJson(raw) : {}
  if (workflowId) all[matchId] = workflowId
  else delete all[matchId]
  storage.setItem(ACTIVE_WORKFLOW_KEY, JSON.stringify(all))
}

export function recallActiveWorkflow(storage: Pick<Storage, 'getItem'> | null, matchId: string): string | null {
  if (!storage) return null
  const raw = storage.getItem(ACTIVE_WORKFLOW_KEY)
  const value = raw ? safeJson(raw)[matchId] : null
  return typeof value === 'string' && value.startsWith('wf_') ? value : null
}

function safeJson(raw: string): Record<string, string> {
  try {
    const value = JSON.parse(raw)
    return value && typeof value === 'object' ? value : {}
  } catch {
    return {}
  }
}

/** Pick the workflow to show after a refresh: the remembered one if it still exists, else the newest RUNNING one,
 * else the newest of any status. */
export function selectWorkflowToShow(workflows: WorkflowStatusView[], remembered: string | null): WorkflowStatusView | null {
  if (!workflows.length) return null
  const sorted = [...workflows].sort((a, b) => String(a.created_at || '').localeCompare(String(b.created_at || '')))
  return sorted.find((w) => w.workflow_id === remembered)
    ?? [...sorted].reverse().find((w) => w.status === 'RUNNING')
    ?? sorted[sorted.length - 1]
}

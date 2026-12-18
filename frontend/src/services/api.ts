// frontend/src/services/api.ts
import type {
  AnnotatedVideoInfo,
  AnalysisSummary,
  CanonicalPlayerDetailResponse,
  CanonicalPlayerMappingResponse,
  DashboardStats,
  HumanReviewSubmitPayload,
  IdentityReviewRecord,
  IdentityWorkspaceSummary,
  Match,
  PipelineDefinition,
  ProcessingJob,
  JobEventRecord,
  JobManifestResponse,
  ReferenceCategory,
  ReferenceImage,
  SystemCapabilities,
  Tracklet,
  InputAnalysisBundle,
  InputAnalysisOverviewResponse,
  OperatorKnowledge,
  RosterManifest,
  PlayerRecord,
  TeamRecord,
  ReviewAuditEvent,
  MatchPlayerAnalytics,
  IdentityMemorySummary,
  ReconciliationRunRequest,
  ReconciliationRunResponse,
  ReconciliationStatusResponse,
  ReconciliationCandidatesResponse,
  ReconciliationCandidateDetailResponse,
  EvidenceSamplesResponse,
  EvidenceContactSheetsResponse,
  ContextSnapshotsResponse,
  IdentityEventSubmitPayload,
  IdentityEventResult,
  CanonicalIdentityListResponse,
  CanonicalIdentityDetailResponse,
  TrackletCanonicalResponse,
  MatchOverview,
  MatchVideosResponse,
  JobVideoOutputs,
  WorkflowStatusView,
  GroupReviewQueue,
  GroupReviewRequest,
  GroupReviewPlan,
  GroupReviewCommitRequest,
  GroupReviewBatchResult,
  GroupReviewDispositionRequest,
  GroupReviewDisposition,
  DifferentPersonRequest,
  CanonicalIdentityTimeline,
  ProposalGroupTimeline,
  ObservationPage,
  TrackletEvidenceView,
  MatchAnalytics,
  TrackletInspection,
  ExportCatalog,
  ExportPage,
  RunDiagnostics,
} from '@/types'

const BASE_URL = import.meta.env?.VITE_API_URL || '/api'

export class ApiError extends Error {
  status: number
  detail: string
  url?: string
  endpoint?: string
  /** Machine-readable code of a structured error (Phase 6 identity routes), e.g. IDENTITY_CONFLICT. */
  code?: string
  /** Full structured error detail when the server returned an object. */
  body?: any

  constructor(status: number, detail: string, url?: string, endpoint?: string, code?: string, body?: any) {
    super(detail)
    this.name = 'ApiError'
    this.status = status
    this.detail = detail
    this.url = url
    this.endpoint = endpoint
    this.code = code
    this.body = body
  }
}

async function request<T>(endpoint: string, options?: RequestInit): Promise<T> {
  const url = `${BASE_URL}${endpoint}`
  const response = await fetch(url, {
    ...options,
    headers: {
      ...(!options?.body || options.body instanceof FormData
        ? {}
        : { 'Content-Type': 'application/json' }),
      ...options?.headers,
    },
  })

  if (!response.ok) {
    let errorDetail = response.statusText || 'Request failed'
    let errorCode: string | undefined
    let errorBody: any
    try {
      const errJson = await response.json()
      const structured = errJson.detail && typeof errJson.detail === 'object' && !Array.isArray(errJson.detail)
      if (structured) {
        errorCode = errJson.detail.code
        errorBody = errJson.detail
      }
      errorDetail =
        typeof errJson.detail === 'string'
          ? errJson.detail
          : Array.isArray(errJson.detail)
          ? errJson.detail.map((e: any) => `${e.loc?.join('.')}: ${e.msg}`).join('; ')
          : structured
          ? errJson.detail.message || errJson.detail.code || errorDetail
          : errJson.message || errorDetail
    } catch {
      // ignore non-json error bodies
    }
    throw new ApiError(
      response.status,
      errorDetail || `Request failed with status ${response.status}`,
      url,
      endpoint,
      errorCode,
      errorBody
    )
  }

  return response.json()
}

// ---------------------------------------------------------------------------
// 1. System, Health & Pipelines
// ---------------------------------------------------------------------------

export async function fetchHealth() {
  return request<{
    status: string
    timestamp: string
    database: string
    registered_pipelines: number
  }>('/health')
}

export async function fetchSystemCapabilities(): Promise<SystemCapabilities> {
  return request<SystemCapabilities>('/system/capabilities')
}

const PARAMETER_UI_META: Record<
  string,
  { name: string; min?: number; max?: number; step?: number; options?: string[] }
> = {
  detector_model_path: { name: 'Verified Detector Checkpoint' },
  reid_backend: { name: 'Swin6 / Re-ID Checkpoint Arm' },
  player_conf: { name: 'Stage 1 Player Confidence', min: 0.05, max: 0.95, step: 0.05 },
  conf_threshold: { name: 'Stage 2 NMS Confidence Gate', min: 0.05, max: 0.95, step: 0.05 },
  nms_iou: { name: 'NMS IoU Threshold', min: 0.1, max: 0.95, step: 0.05 },
  min_crop_height: { name: 'Swin6 Min Crop Height (px)', min: 32, max: 256, step: 8 },
  tracker_iou: { name: 'Tracker IoU Gate', min: 0.05, max: 0.9, step: 0.05 },
  deep_eiou_track_thresh: { name: 'Deep-EIoU High Detection Gate', min: 0.1, max: 0.95, step: 0.05 },
  deep_eiou_tentative_max_misses: { name: 'Tentative Tracklet Max Misses', min: 0, max: 5, step: 1 },
  aflink_gap: { name: 'AFLink Max Frame Gap', min: 10, max: 120, step: 5 },
  gsi_tau: { name: 'GSI Smoothing Tau (frames)', min: 2, max: 30, step: 1 },
  smoothing_method: { name: 'Smoothing Method', options: ['gsi'] },
  render_annotated_video: { name: 'Auto-Render Annotated Overlay MP4' },
  max_age: { name: 'Tracklet Max Age (frames)', min: 5, max: 120, step: 5 },
  min_det_score: { name: 'Face Detection Threshold', min: 0.1, max: 0.95, step: 0.05 },
  min_face_size: { name: 'Minimum Face Size (px)', min: 20, max: 200, step: 10 },
  sim_threshold: { name: 'Cosine Similarity Threshold', min: 0.1, max: 0.95, step: 0.05 },
}

export async function fetchPipelines(): Promise<PipelineDefinition[]> {
  const data = await request<any>('/pipelines')
  const rawList = Array.isArray(data) ? data : data.pipelines || []
  return rawList.map((p: any) => {
    const detOpts = Array.isArray(p.available_detectors)
      ? p.available_detectors.map((d: any) => d.relative_path)
      : []
    const reidOpts = Array.isArray(p.available_reid_backends)
      ? p.available_reid_backends.map((r: any) => r.backend)
      : []
    return {
      id: p.pipeline_id || p.id,
      name: p.name,
      version: p.version,
      status: p.status || 'Unavailable',
      verified: Boolean(p.verified),
      implemented_in_code: Boolean(p.implemented_in_code),
      execution_connected: Boolean(p.execution_connected),
      runtime_ready: Boolean(p.runtime_ready),
      missing_requirements: Array.isArray(p.missing_requirements) ? p.missing_requirements : [],
      runtime_notes: Array.isArray(p.runtime_notes) ? p.runtime_notes : [],
      available_detectors: Array.isArray(p.available_detectors) ? p.available_detectors : [],
      available_reid_backends: Array.isArray(p.available_reid_backends) ? p.available_reid_backends : [],
      description: p.description || '',
      supported_conditions: p.supported_conditions || [],
      competition_formats: p.competition_formats || [],
      recommended_for: p.recommended_for || '',
      default_parameters: p.default_parameters || {},
      parameters: Object.entries(p.default_parameters || {}).map(([key, val]) => {
        const meta = PARAMETER_UI_META[key]
        const dynamicOptions =
          key === 'detector_model_path' && detOpts.length > 0
            ? detOpts
            : key === 'reid_backend' && reidOpts.length > 0
            ? reidOpts
            : meta?.options
        return {
          key,
          name: meta?.name || key.replace(/_/g, ' ').toUpperCase(),
          type: dynamicOptions
            ? 'select'
            : typeof val === 'number'
            ? 'number'
            : typeof val === 'boolean'
            ? 'boolean'
            : 'text',
          default: val as string | number | boolean,
          options: dynamicOptions,
          min: meta?.min,
          max: meta?.max,
          step: meta?.step,
        }
      }),
      input_requirements: p.input_requirements || [],
      output_capabilities: p.output_capabilities || [],
      is_default: Boolean(p.is_default),
    }
  })
}

// ---------------------------------------------------------------------------
// 2. Dashboard
// ---------------------------------------------------------------------------

export async function fetchDashboardStats(): Promise<DashboardStats> {
  return request<DashboardStats>('/dashboard/stats')
}

// ---------------------------------------------------------------------------
// 3. Match Management
// ---------------------------------------------------------------------------

function normalizeMatch(m: any): Match {
  return {
    ...m,
    identification_conditions: m.identification_conditions || m.player_identification_conditions || 'Unknown',
    player_identification_conditions: m.player_identification_conditions || m.identification_conditions || 'Unknown',
    video_uploaded: Boolean(m.video_uploaded ?? Boolean(m.video_path)),
    roster_available: Boolean(m.roster_available),
    has_reference_images: Boolean(m.has_reference_images),
    video_size_mb: typeof m.video_size_mb === 'number' ? m.video_size_mb : null,
  }
}

export async function fetchMatches(filters?: {
  competition_format?: string
  identification_conditions?: string
  status?: string
  search?: string
}): Promise<{ matches: Match[]; total: number }> {
  const params = new URLSearchParams()
  if (filters?.competition_format && filters.competition_format !== 'All') {
    params.append('competition_format', filters.competition_format)
  }
  if (filters?.identification_conditions && filters.identification_conditions !== 'All') {
    params.append('identification_conditions', filters.identification_conditions)
  }
  if (filters?.status && filters.status !== 'All') {
    params.append('status', filters.status)
  }
  if (filters?.search) {
    params.append('search', filters.search)
  }

  const qs = params.toString() ? `?${params.toString()}` : ''
  const res = await request<any>(`/matches${qs}`)
  const rawList = Array.isArray(res) ? res : res.matches || []
  const matches: Match[] = rawList.map(normalizeMatch)
  return { matches, total: matches.length }
}

export async function fetchMatch(matchId: string): Promise<Match> {
  const res = await request<any>(`/matches/${matchId}`)
  return normalizeMatch(res.match || res)
}

export async function createMatch(payload: {
  name: string
  match_date: string
  venue?: string
  team_a: string
  team_b: string
  competition_format: string
  identification_conditions?: string
  player_identification_conditions?: string
  jersey_number_visibility: string
  roster_available?: boolean
  reference_images_available?: boolean
  has_reference_images?: boolean
}): Promise<{ ok: boolean; match_id: string; message: string }> {
  return request<{ ok: boolean; match_id: string; message: string }>('/matches', {
    method: 'POST',
    body: JSON.stringify({
      name: payload.name,
      match_date: payload.match_date,
      venue: payload.venue || undefined,
      team_a: payload.team_a,
      team_b: payload.team_b,
      competition_format: payload.competition_format,
      player_identification_conditions:
        payload.player_identification_conditions || payload.identification_conditions || 'Unknown',
      jersey_number_visibility: payload.jersey_number_visibility,
      roster_available: Boolean(payload.roster_available),
      has_reference_images: Boolean(
        payload.has_reference_images ?? payload.reference_images_available
      ),
    }),
  })
}

export async function deleteMatch(matchId: string): Promise<{ ok: boolean; message: string }> {
  return request<{ ok: boolean; message: string }>(`/matches/${matchId}`, {
    method: 'DELETE',
  })
}

// ---------------------------------------------------------------------------
// 4. Video Upload & Pipeline Processing
// ---------------------------------------------------------------------------

export async function uploadMatchVideo(
  matchId: string,
  file: File
): Promise<{
  ok: boolean
  video_filename: string
  file_size_mb?: number
  video_path: string
  frames?: number
  duration_s?: number
  fps?: number
  message?: string
}> {
  const formData = new FormData()
  formData.append('video', file)

  return request(`/matches/${matchId}/video`, {
    method: 'POST',
    body: formData,
  })
}

export async function startPipelineProcessing(
  matchId: string,
  payload: { pipeline_id: string; parameters?: Record<string, any>; acknowledge_warnings?: boolean }
): Promise<{ ok: boolean; job_id: string; status: string; message?: string; current_stage?: string }> {
  return request(`/matches/${matchId}/process`, {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function fetchJobEvents(matchId: string, jobId: string): Promise<JobEventRecord[]> {
  return request<JobEventRecord[]>(`/matches/${matchId}/jobs/${jobId}/events`)
}

export async function fetchJobManifest(matchId: string, jobId: string): Promise<JobManifestResponse> {
  return request<JobManifestResponse>(`/matches/${matchId}/jobs/${jobId}/manifest`)
}

export async function fetchMatchJobs(matchId: string): Promise<ProcessingJob[]> {
  const data = await request<any>(`/matches/${matchId}/jobs`)
  const raw = Array.isArray(data) ? data : data.jobs || []
  return raw.map((j: any) => ({
    ...j,
    job_id: j.job_id || j.id || 'job_unknown',
    logs_text: j.logs || j.logs_text || '',
  }))
}

export async function fetchJobDetail(jobId: string): Promise<ProcessingJob> {
  const data = await request<any>(`/jobs/${jobId}`)
  const raw = data.job || data
  return {
    ...raw,
    job_id: raw.job_id || raw.id || jobId,
    logs_text: raw.logs || raw.logs_text || '',
  }
}

// ---------------------------------------------------------------------------
// 5. Reference Image Library
// ---------------------------------------------------------------------------

function normalizeReferenceImage(r: any): ReferenceImage {
  const resolvedName = r.file_name || r.filename || r.image_id || 'unnamed-image'
  const sizeBytes = typeof r.file_size_bytes === 'number' ? r.file_size_bytes : undefined
  return {
    ...r,
    file_name: resolvedName,
    filename: resolvedName,
    file_size_bytes: sizeBytes,
    file_size_kb:
      typeof r.file_size_kb === 'number'
        ? r.file_size_kb
        : sizeBytes !== undefined
        ? Math.max(1, Math.round(sizeBytes / 1024))
        : undefined,
  }
}

export async function fetchReferenceCategories(): Promise<ReferenceCategory[]> {
  const data = await request<any>('/reference-categories')
  return Array.isArray(data) ? data : data.categories || []
}

export async function fetchReferenceImages(
  matchId: string,
  filters?: { category?: string; team?: string; search?: string }
): Promise<{ images: ReferenceImage[]; total: number }> {
  const params = new URLSearchParams()
  if (filters?.category && filters.category !== 'All' && filters.category !== 'ALL') {
    params.append('category', filters.category)
  }
  if (filters?.team && filters.team !== 'All' && filters.team !== 'ALL') {
    params.append('team', filters.team)
  }
  if (filters?.search) {
    params.append('search', filters.search)
  }

  const qs = params.toString() ? `?${params.toString()}` : ''
  const data = await request<any>(`/matches/${matchId}/reference-images${qs}`)
  const raw = Array.isArray(data) ? data : data.images || []
  const images = raw.map(normalizeReferenceImage)
  return { images, total: images.length }
}

export async function uploadReferenceImage(
  matchId: string,
  formData: FormData
): Promise<{ ok: boolean; image_id: string; file_name: string; category: string; team: string; message?: string }> {
  return request(`/matches/${matchId}/reference-images`, {
    method: 'POST',
    body: formData,
  })
}

export async function deleteReferenceImage(imageId: string): Promise<{ ok: boolean; message: string }> {
  return request<{ ok: boolean; message: string }>(`/reference-images/${imageId}`, {
    method: 'DELETE',
  })
}

// ---------------------------------------------------------------------------
// 6. Analysis Workspace & Tracklets
// ---------------------------------------------------------------------------

export async function fetchAnalysisSummary(matchId: string, jobId?: string | null): Promise<AnalysisSummary | null> {
  try {
    const qs = jobId ? `?job_id=${encodeURIComponent(jobId)}` : ''
    return await request<AnalysisSummary>(`/matches/${matchId}/analysis${qs}`)
  } catch (err) {
    if (err instanceof ApiError && err.status === 404) {
      return null
    }
    throw err
  }
}

function normalizeTracklet(t: any, matchId: string): Tracklet {
  const rawCands = Array.isArray(t.candidates)
    ? t.candidates
    : Array.isArray(t.candidate_identities)
    ? t.candidate_identities
    : []
  return {
    ...t,
    tracklet_id: t.tracklet_id,
    track_id: Number(t.track_id),
    match_id: t.match_id || matchId,
    job_id: t.job_id,
    start_frame: Number(t.start_frame ?? 0),
    end_frame: Number(t.end_frame ?? 0),
    duration_frames: Number(t.duration_frames ?? 0),
    duration_seconds: Number(t.duration_seconds ?? 0),
    mean_crop_height: t.mean_crop_height ?? t.crop_height_mean ?? null,
    embedding_quality: t.embedding_quality ?? null,
    embedding_status: t.embedding_status ?? 'unknown',
    candidate_team: t.candidate_team ?? t.team_candidate ?? null,
    team_confidence: t.team_confidence ?? null,
    detected_jersey_number: t.detected_jersey_number ?? t.jersey_number ?? null,
    jersey_confidence: t.jersey_confidence ?? null,
    crops: Array.isArray(t.crops) ? t.crops : [],
    candidates: rawCands.map((c: any) => ({
      ...c,
      candidate_id: c.candidate_id,
      player_id: String(c.player_id || c.candidate_player_id || ''),
      name: String(c.name || c.candidate_player_name || 'Unnamed'),
      team: String(c.team || c.candidate_team_name || ''),
      jersey: c.jersey || c.roster_jersey || c.supplied_jersey_number || undefined,
      confidence: typeof c.confidence === 'number' ? c.confidence : undefined,
      similarity_score: typeof c.similarity_score === 'number' ? c.similarity_score : (typeof c.appearance_similarity_mean === 'number' ? c.appearance_similarity_mean : null),
      evidence_type: String(c.evidence_type || 'Unknown'),
      supporting_evidence: Array.isArray(c.supporting_evidence) ? c.supporting_evidence : [],
      conflicting_evidence: Array.isArray(c.conflicting_evidence) ? c.conflicting_evidence : [],
    })),
    human_review_status: t.human_review_status || t.review_status || 'pending',
    confirmed_player_name: t.confirmed_player_name ?? t.reviewed_player ?? null,
    reviewer_notes: t.reviewer_notes ?? null,
  }
}

export async function fetchTracklets(
  matchId: string,
  filters?: {
    lifecycle_state?: string
    review_status?: string
    assigned_status?: 'all' | 'assigned' | 'unassigned' | string
    team?: string
    job_id?: string
    limit?: number
    offset?: number
  }
): Promise<{
  tracklets: Tracklet[]
  total: number
  limit: number
  offset: number
  initialized: boolean
  lineage_available?: boolean
  identity_manifest_available?: boolean
  evidence_available?: boolean
  evidence_status?: string
  evidence_error?: string | null
  job_id?: string | null
  staleness?: { exists: boolean; is_stale: boolean; stale_reasons: string[] }
  audit_history?: ReviewAuditEvent[]
}> {
  const params = new URLSearchParams()
  if (filters?.job_id) {
    params.append('job_id', filters.job_id)
  }
  if (filters?.lifecycle_state && filters.lifecycle_state !== 'all' && filters.lifecycle_state !== 'All' && filters.lifecycle_state !== 'ALL') {
    params.append('lifecycle_state', filters.lifecycle_state)
  }
  if (filters?.review_status && filters.review_status !== 'all' && filters.review_status !== 'All' && filters.review_status !== 'ALL') {
    params.append('review_status', filters.review_status)
  }
  if (filters?.assigned_status && filters.assigned_status !== 'all' && filters.assigned_status !== 'All' && filters.assigned_status !== 'ALL') {
    params.append('assigned_status', filters.assigned_status)
  }
  if (filters?.team && filters.team !== 'all' && filters.team !== 'All' && filters.team !== 'ALL') {
    params.append('team', filters.team)
  }
  if (typeof filters?.limit === 'number') {
    params.append('limit', String(filters.limit))
  }
  if (typeof filters?.offset === 'number') {
    params.append('offset', String(filters.offset))
  }

  const qs = params.toString() ? `?${params.toString()}` : ''
  const data = await request<any>(`/matches/${matchId}/tracklets${qs}`)
  const rawList = Array.isArray(data) ? data : data.tracklets || []
  const tracklets = rawList.map((t: any) => normalizeTracklet(t, matchId))
  return {
    tracklets,
    total: typeof data?.total === 'number' ? data.total : tracklets.length,
    limit: typeof data?.limit === 'number' ? data.limit : (filters?.limit ?? 50),
    offset: typeof data?.offset === 'number' ? data.offset : (filters?.offset ?? 0),
    initialized: Boolean(data?.initialized),
    lineage_available: Boolean(data?.lineage_available),
    identity_manifest_available:
      typeof data?.identity_manifest_available === 'boolean' ? data.identity_manifest_available : undefined,
    evidence_available:
      typeof data?.evidence_available === 'boolean' ? data.evidence_available : undefined,
    evidence_status: typeof data?.evidence_status === 'string' ? data.evidence_status : undefined,
    evidence_error: typeof data?.evidence_error === 'string' ? data.evidence_error : null,
    job_id: data?.job_id ?? null,
    staleness: data?.staleness,
    audit_history: Array.isArray(data?.audit_history) ? data.audit_history : [],
  }
}

// ---------------------------------------------------------------------------
// 7. Human Identity Review
// ---------------------------------------------------------------------------

export async function fetchReconciliationRuns(
  matchId: string,
  jobId: string
): Promise<{ match_id: string; job_id: string; runs: ReconciliationStatusResponse[] }> {
  return request<{ match_id: string; job_id: string; runs: ReconciliationStatusResponse[] }>(
    `/matches/${matchId}/jobs/${jobId}/identity/reconciliation/runs`
  )
}

// ---------------------------------------------------------------------------
// Prompt 07: Blind Ground-Truth Annotation & Quantitative Evaluation API
// ---------------------------------------------------------------------------

export async function createGroundTruthDataset(
  matchId: string,
  jobId: string,
  payload: {
    annotator_id: string
    dataset_split?: string
    double_annotation_enabled?: boolean
    notes?: string
  }
) {
  return request<import('../types').GroundTruthDatasetManifest>(
    `/matches/${matchId}/jobs/${jobId}/ground-truth/datasets`,
    {
      method: 'POST',
      body: JSON.stringify(payload),
    }
  )
}

export async function fetchGroundTruthDatasets(matchId: string, jobId?: string) {
  const qs = jobId ? `?job_id=${encodeURIComponent(jobId)}` : ''
  return request<{
    match_id: string
    job_id?: string | null
    datasets: import('../types').GroundTruthDatasetManifest[]
  }>(`/matches/${matchId}/ground-truth/datasets${qs}`)
}

export async function fetchGroundTruthDataset(matchId: string, datasetId: string) {
  return request<
    import('../types').GroundTruthDatasetManifest & {
      identities: import('../types').GroundTruthIdentity[]
      annotations: Array<Record<string, any>>
    }
  >(`/matches/${matchId}/ground-truth/datasets/${datasetId}`)
}

export async function createGroundTruthIdentity(
  matchId: string,
  datasetId: string,
  payload: {
    annotator_id: string
    gt_identity_key?: string
    roster_player_id?: string
    display_label?: string
    jersey_number?: string
    team_id?: string
    supporting_reference_info?: string
    annotation_notes?: string
  }
) {
  return request<import('../types').GroundTruthIdentity>(
    `/matches/${matchId}/ground-truth/datasets/${datasetId}/identities`,
    {
      method: 'POST',
      body: JSON.stringify(payload),
    }
  )
}

export async function fetchGroundTruthTracklets(
  matchId: string,
  datasetId: string,
  params?: {
    annotation_status?: string
    gt_identity_key?: string
    adjudication_status?: string
    tracklet_id?: string
    limit?: number
    offset?: number
  }
) {
  const search = new URLSearchParams()
  if (params?.annotation_status && params.annotation_status !== 'all') {
    search.set('annotation_status', params.annotation_status)
  }
  if (params?.gt_identity_key && params.gt_identity_key !== 'all') {
    search.set('gt_identity_key', params.gt_identity_key)
  }
  if (params?.adjudication_status && params.adjudication_status !== 'all') {
    search.set('adjudication_status', params.adjudication_status)
  }
  if (params?.tracklet_id) {
    search.set('tracklet_id', params.tracklet_id)
  }
  if (typeof params?.limit === 'number') search.set('limit', String(params.limit))
  if (typeof params?.offset === 'number') search.set('offset', String(params.offset))
  const qs = search.toString() ? `?${search.toString()}` : ''
  return request<import('../types').GroundTruthTrackletsResponse>(
    `/matches/${matchId}/ground-truth/datasets/${datasetId}/tracklets${qs}`
  )
}

export async function fetchGroundTruthTrackletDetail(
  matchId: string,
  datasetId: string,
  trackletId: string
) {
  return request<import('../types').GroundTruthTrackletDetailResponse>(
    `/matches/${matchId}/ground-truth/datasets/${datasetId}/tracklets/${encodeURIComponent(trackletId)}`
  )
}

export async function annotateGroundTruthTracklet(
  matchId: string,
  datasetId: string,
  trackletId: string,
  payload: {
    annotator_id: string
    label_status: string
    gt_identity_key?: string
    roster_player_id?: string
    annotation_confidence?: string
    annotation_note?: string
    condition_tags?: string[]
    evidence_refs?: Array<Record<string, any>>
    change_reason?: string
    adjudicate?: boolean
  }
) {
  return request<{
    annotation: Record<string, any>
    event: Record<string, any>
    completeness: import('../types').GroundTruthCompletenessCounts
  }>(`/matches/${matchId}/ground-truth/datasets/${datasetId}/tracklets/${encodeURIComponent(trackletId)}/annotate`, {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function fetchGroundTruthEvents(matchId: string, datasetId: string) {
  return request<{ match_id: string; dataset_id: string; events: Array<Record<string, any>> }>(
    `/matches/${matchId}/ground-truth/datasets/${datasetId}/events`
  )
}

export async function freezeGroundTruthDataset(
  matchId: string,
  datasetId: string,
  payload: { annotator_id: string; freeze_note?: string }
) {
  return request<import('../types').GroundTruthDatasetManifest>(
    `/matches/${matchId}/ground-truth/datasets/${datasetId}/freeze`,
    {
      method: 'POST',
      body: JSON.stringify(payload),
    }
  )
}

export async function createGroundTruthRevision(
  matchId: string,
  datasetId: string,
  payload: { annotator_id: string; reason?: string }
) {
  return request<import('../types').GroundTruthDatasetManifest>(
    `/matches/${matchId}/ground-truth/datasets/${datasetId}/new-revision`,
    {
      method: 'POST',
      body: JSON.stringify(payload),
    }
  )
}

export async function runReIDEvaluation(
  matchId: string,
  payload: {
    dataset_id: string
    reconciliation_run_id: string
    job_id?: string
    force_rebuild?: boolean
    notes?: string
  }
) {
  return request<import('../types').ReIDEvaluationDetailResponse>(
    `/matches/${matchId}/evaluation/runs`,
    {
      method: 'POST',
      body: JSON.stringify(payload),
    }
  )
}

export async function fetchReIDEvaluations(matchId: string, jobId?: string) {
  const qs = jobId ? `?job_id=${encodeURIComponent(jobId)}` : ''
  return request<{
    match_id: string
    job_id?: string | null
    runs: import('../types').ReIDEvaluationManifest[]
  }>(`/matches/${matchId}/evaluation/runs${qs}`)
}

export async function fetchReIDEvaluation(matchId: string, evalRunId: string) {
  return request<import('../types').ReIDEvaluationDetailResponse>(
    `/matches/${matchId}/evaluation/runs/${evalRunId}`
  )
}

export async function fetchReIDEvaluationQueries(
  matchId: string,
  evalRunId: string,
  params?: {
    gap_bucket?: string
    verdict?: string
    tracklet_id?: string
    limit?: number
    offset?: number
  }
) {
  const search = new URLSearchParams()
  if (params?.gap_bucket && params.gap_bucket !== 'all') search.set('gap_bucket', params.gap_bucket)
  if (params?.verdict && params.verdict !== 'all') search.set('verdict', params.verdict)
  if (params?.tracklet_id) search.set('tracklet_id', params.tracklet_id)
  if (typeof params?.limit === 'number') search.set('limit', String(params.limit))
  if (typeof params?.offset === 'number') search.set('offset', String(params.offset))
  const qs = search.toString() ? `?${search.toString()}` : ''
  return request<import('../types').ReIDEvaluationQueriesResponse>(
    `/matches/${matchId}/evaluation/runs/${evalRunId}/queries${qs}`
  )
}

export function getReIDEvaluationExportUrl(
  matchId: string,
  evalRunId: string,
  format: 'json' | 'csv' | 'markdown'
): string {
  return `${BASE_URL}/matches/${matchId}/evaluation/runs/${evalRunId}/export?format=${format}`
}

export async function fetchMatchReviews(matchId: string): Promise<IdentityReviewRecord[]> {
  const data = await request<any>(`/matches/${matchId}/reviews`)
  return Array.isArray(data) ? data : data.reviews || []
}

export async function submitIdentityReview(
  matchId: string,
  payload: HumanReviewSubmitPayload
): Promise<{
  ok: boolean
  review_id: string
  job_id?: string
  track_id: number
  tracklet_id?: string
  action: string
  lifecycle_state?: string
  assigned_player?: string | null
  identity_memory?: IdentityMemorySummary
  message: string
}> {
  return request(`/matches/${matchId}/reviews`, {
    method: 'POST',
    body: JSON.stringify({
      track_id: payload.track_id,
      action: payload.action,
      job_id: payload.job_id,
      candidate_id: payload.candidate_id,
      assigned_player_id: payload.assigned_player_id,
      assigned_player_name: payload.assigned_player_name,
      confidence: payload.confidence ?? 1.0,
      notes: payload.notes,
      reviewer: payload.reviewer,
      acknowledge_overlap: Boolean(payload.acknowledge_overlap),
      ...(payload.idempotency_key ? { idempotency_key: payload.idempotency_key } : {}),
    }),
  })
}

// ---------------------------------------------------------------------------
// Phase 6: canonical identity events (event-first, idempotent) and canonical reads
// ---------------------------------------------------------------------------

/** A fresh idempotency key. Reuse the SAME key when retrying the same operation (network failure, timeout). */
export function newIdempotencyKey(prefix = 'ide'): string {
  const random =
    (globalThis.crypto as Crypto | undefined)?.randomUUID?.() ??
    `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`
  return `${prefix}-${random}`
}

/**
 * Submit one authoritative identity event. Resolves for 201 (committed) and 200 (idempotent replay of an already
 * committed event). A resolved result with outcome COMMITTED_PROJECTION_RECOVERY_REQUIRED is still committed.
 * Rejects with ApiError (code: IDENTITY_CONFLICT, STALE_CANONICAL_REVISION, IDEMPOTENCY_KEY_REUSED,
 * AUTHORITATIVE_LOG_RECOVERY_REQUIRED, ...) when nothing was committed.
 */
export async function submitIdentityEvent(
  matchId: string,
  payload: IdentityEventSubmitPayload
): Promise<IdentityEventResult> {
  const res = await request<Omit<IdentityEventResult, 'outcome'>>(`/matches/${matchId}/identity/events`, {
    method: 'POST',
    body: JSON.stringify(payload),
  })
  const outcome: IdentityEventResult['outcome'] = res.projection_recovery_required
    ? 'COMMITTED_PROJECTION_RECOVERY_REQUIRED'
    : res.idempotent_replay
    ? 'IDEMPOTENT_REPLAY'
    : 'COMMITTED'
  return { ...res, outcome }
}

export function identityErrorCode(error: unknown): string | undefined {
  return error instanceof ApiError ? error.code : undefined
}

export function isStaleCanonicalRevision(error: unknown): boolean {
  return identityErrorCode(error) === 'STALE_CANONICAL_REVISION'
}

export function isIdentityConflict(error: unknown): boolean {
  return identityErrorCode(error) === 'IDENTITY_CONFLICT'
}

export async function fetchCanonicalIdentities(
  matchId: string,
  options: { state?: string | string[]; limit?: number; offset?: number } = {}
): Promise<CanonicalIdentityListResponse> {
  const params = new URLSearchParams()
  if (options.state) params.set('state', Array.isArray(options.state) ? options.state.join(',') : options.state)
  if (options.limit !== undefined) params.set('limit', String(options.limit))
  if (options.offset !== undefined) params.set('offset', String(options.offset))
  const qs = params.toString() ? `?${params.toString()}` : ''
  return request<CanonicalIdentityListResponse>(`/matches/${matchId}/canonical-identities${qs}`)
}

export async function fetchCanonicalIdentity(
  matchId: string,
  canonicalIdentityId: string
): Promise<CanonicalIdentityDetailResponse> {
  return request<CanonicalIdentityDetailResponse>(
    `/matches/${matchId}/canonical-identities/${encodeURIComponent(canonicalIdentityId)}`
  )
}

export async function fetchTrackletCanonicalIdentity(
  matchId: string,
  jobId: string,
  trackletId: string | number
): Promise<TrackletCanonicalResponse> {
  return request<TrackletCanonicalResponse>(
    `/matches/${matchId}/jobs/${jobId}/tracklets/${encodeURIComponent(String(trackletId))}/canonical`
  )
}

export async function fetchIdentityProjectionStatus(matchId: string): Promise<Record<string, any>> {
  return request<Record<string, any>>(`/matches/${matchId}/identity/projection-status`)
}

// ---------------------------------------------------------------------------
// Phase 8C: product APIs (see SPORTSALGO_FRONTEND_API_REFERENCE.md). Machine proposals are never authoritative;
// only explicit human review batches / identity events change canonical identities.
// ---------------------------------------------------------------------------
function qs(params: Record<string, string | number | boolean | undefined | null>): string {
  const search = new URLSearchParams()
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null && value !== '') search.set(key, String(value))
  }
  const text = search.toString()
  return text ? `?${text}` : ''
}

export async function fetchMatchOverview(
  matchId: string,
  options: { jobId?: string; proposalRunId?: string; includeVideoFreshness?: boolean } = {}
): Promise<MatchOverview> {
  return request<MatchOverview>(
    `/matches/${matchId}/overview${qs({
      job_id: options.jobId,
      proposal_run_id: options.proposalRunId,
      include_video_freshness: options.includeVideoFreshness,
    })}`
  )
}

export async function fetchMatchWorkflows(matchId: string): Promise<{ match_id: string; workflows: WorkflowStatusView[] }> {
  return request(`/matches/${matchId}/workflows`)
}

export async function fetchWorkflowStatus(matchId: string, workflowId: string): Promise<WorkflowStatusView> {
  return request<WorkflowStatusView>(`/matches/${matchId}/workflows/${encodeURIComponent(workflowId)}`)
}

export async function fetchMatchVideos(
  matchId: string,
  options: { jobId?: string; includeFreshness?: boolean } = {}
): Promise<MatchVideosResponse> {
  return request<MatchVideosResponse>(
    `/matches/${matchId}/videos${qs({ job_id: options.jobId, include_freshness: options.includeFreshness })}`
  )
}

export async function fetchJobVideoOutputs(matchId: string, jobId: string): Promise<JobVideoOutputs> {
  return request<JobVideoOutputs>(`/matches/${matchId}/jobs/${jobId}/videos`)
}

export async function requestVideoRender(
  matchId: string,
  jobId: string,
  body: { mode: 'RAW' | 'PROPOSED' | 'CANONICAL'; proposal_run_id?: string; scale?: number; include_audio?: boolean }
): Promise<Record<string, any>> {
  return request(`/matches/${matchId}/jobs/${jobId}/videos`, { method: 'POST', body: JSON.stringify(body) })
}

/** Browser-playable URL of the match's registered source video (HTTP byte ranges supported). */
export function sourceVideoUrl(matchId: string): string {
  return `${BASE_URL}/matches/${matchId}/source-video`
}

/** Absolute URL of a registered render (server-relative `download_url` from the video registry). */
export function videoDownloadUrl(downloadUrl: string): string {
  return downloadUrl.startsWith('/api/') ? `${BASE_URL}${downloadUrl.slice(4)}` : downloadUrl
}

export async function fetchGroupReviewQueue(matchId: string, proposalRunId: string): Promise<GroupReviewQueue> {
  return request<GroupReviewQueue>(
    `/matches/${matchId}/identity/grouping-proposals/runs/${encodeURIComponent(proposalRunId)}/review-queue`
  )
}

export async function fetchProposalGroupTimeline(
  matchId: string,
  proposalRunId: string,
  groupId: string
): Promise<ProposalGroupTimeline> {
  return request<ProposalGroupTimeline>(
    `/matches/${matchId}/identity/grouping-proposals/runs/${encodeURIComponent(proposalRunId)}/groups/${encodeURIComponent(groupId)}/timeline`
  )
}

/** Side-effect-free review plan (whole-component validation; nothing is written). */
export async function previewGroupReviewPlan(matchId: string, body: GroupReviewRequest): Promise<GroupReviewPlan> {
  return request<GroupReviewPlan>(`/matches/${matchId}/identity/review/plan`, {
    method: 'POST',
    body: JSON.stringify(body),
  })
}

/**
 * Commit a group review batch. Resolves for 201 / 200 and also for 409 batch outcomes (REFUSED,
 * STALE_REVIEW_PLAN, PARTIALLY_COMMITTED) so the UI can show what was and was not committed; `http_status` tells
 * them apart. Retry with the SAME idempotency_key to resume a PARTIALLY_COMMITTED or interrupted batch.
 * Rejects with ApiError for validation errors (422) and coded refusals without a batch body.
 */
export async function submitGroupReviewBatch(
  matchId: string,
  body: GroupReviewCommitRequest
): Promise<GroupReviewBatchResult> {
  const url = `${BASE_URL}/matches/${matchId}/identity/review/batches`
  const response = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  let data: any = null
  try {
    data = await response.json()
  } catch {
    data = null
  }
  if (data && typeof data === 'object' && typeof data.batch_status === 'string') {
    return { ...data, http_status: response.status } as GroupReviewBatchResult
  }
  const detail = data?.detail
  const structured = detail && typeof detail === 'object' && !Array.isArray(detail)
  throw new ApiError(
    response.status,
    structured ? detail.message || detail.code : typeof detail === 'string' ? detail : response.statusText,
    url,
    `/matches/${matchId}/identity/review/batches`,
    structured ? detail.code : undefined,
    structured ? detail : undefined
  )
}

export function batchNeedsResume(result: Pick<GroupReviewBatchResult, 'batch_status'>): boolean {
  return ['PARTIALLY_COMMITTED', 'IN_PROGRESS', 'INTERRUPTED_BEFORE_FIRST_COMMIT', 'RECOVERY_REQUIRED',
    'COMMITTED_PROJECTIONS_PENDING'].includes(result.batch_status)
}

export async function fetchGroupReviewBatch(matchId: string, batchId: string): Promise<GroupReviewBatchResult> {
  return request<GroupReviewBatchResult>(`/matches/${matchId}/identity/review/batches/${encodeURIComponent(batchId)}`)
}

export async function recordGroupReviewDisposition(
  matchId: string,
  body: GroupReviewDispositionRequest
): Promise<{ ok: boolean; outcome: 'RECORDED' | 'ALREADY_RECORDED'; disposition: GroupReviewDisposition; authoritative: false }> {
  return request(`/matches/${matchId}/identity/review/dispositions`, { method: 'POST', body: JSON.stringify(body) })
}

export async function fetchGroupReviewDispositions(
  matchId: string,
  options: { proposalRunId?: string; proposalGroupId?: string } = {}
): Promise<{ total: number; dispositions: GroupReviewDisposition[]; authoritative: false; journal_status: string }> {
  return request(
    `/matches/${matchId}/identity/review/dispositions${qs({
      proposal_run_id: options.proposalRunId,
      proposal_group_id: options.proposalGroupId,
    })}`
  )
}

/** Explicit DIFFERENT_PERSON: an authoritative cannot-link event (never implied by a rejection). */
export async function recordDifferentPerson(
  matchId: string,
  body: DifferentPersonRequest
): Promise<IdentityEventResult & { decision: 'DIFFERENT_PERSON'; disposition: unknown }> {
  return request(`/matches/${matchId}/identity/review/different-person`, { method: 'POST', body: JSON.stringify(body) })
}

/** Dry run of POST /identity/events: same validation and coded refusals, nothing appended. */
export async function validateIdentityEvent(
  matchId: string,
  payload: IdentityEventSubmitPayload
): Promise<{ valid: boolean; would_commit: boolean; outcome: string; canonical_revision: string; new_conflicts?: unknown[] }> {
  return request(`/matches/${matchId}/identity/events/validate`, { method: 'POST', body: JSON.stringify(payload) })
}

export async function fetchCanonicalIdentityTimeline(
  matchId: string,
  canonicalIdentityId: string,
  options: { maxIntervals?: number } = {}
): Promise<CanonicalIdentityTimeline> {
  return request<CanonicalIdentityTimeline>(
    `/matches/${matchId}/canonical-identities/${encodeURIComponent(canonicalIdentityId)}/timeline${qs({
      max_intervals: options.maxIntervals,
    })}`
  )
}

export async function fetchCanonicalIdentityObservations(
  matchId: string,
  canonicalIdentityId: string,
  options: { limit?: number; offset?: number; includeSynthetic?: boolean; stride?: number } = {}
): Promise<ObservationPage & { canonical_identity_id: string; canonical_revision: string }> {
  return request(
    `/matches/${matchId}/canonical-identities/${encodeURIComponent(canonicalIdentityId)}/observations${qs({
      limit: options.limit,
      offset: options.offset,
      include_synthetic: options.includeSynthetic,
      stride: options.stride,
    })}`
  )
}

export async function fetchIdentityPlayerMetrics(
  matchId: string,
  options: { limit?: number; offset?: number } = {}
): Promise<{ total: number; identities: Array<Record<string, any>>; unsupported_metrics: Record<string, string> }> {
  return request(`/matches/${matchId}/identity/player-metrics${qs({ limit: options.limit, offset: options.offset })}`)
}

export async function fetchTrackletEvidence(
  matchId: string,
  jobId: string,
  trackletId: string | number
): Promise<TrackletEvidenceView> {
  return request<TrackletEvidenceView>(
    `/matches/${matchId}/jobs/${jobId}/tracklets/${encodeURIComponent(String(trackletId))}/evidence`
  )
}

export async function initializeRoster(matchId: string): Promise<RosterManifest & { initialized: true }> {
  return request(`/matches/${matchId}/roster/initialize`, { method: 'POST' })
}

// ---------------------------------------------------------------------------
// Phase 9A: workflow control, proposal browsing, render jobs and recovery (existing backend routes only)
// ---------------------------------------------------------------------------
export interface WorkflowSubmitResult extends WorkflowStatusView {
  outcome: 'CREATED' | 'DEDUPLICATED' | 'RESUMED' | 'REUSED_COMPLETED'
}

export async function fetchWorkflowPreflight(
  matchId: string,
  options: { sourceJobId?: string | null; processingProfile?: string } = {},
  signal?: AbortSignal
): Promise<{ status: 'READY' | 'WARNINGS' | 'BLOCKED' | string; blocking_codes?: string[]; checks?: unknown; [key: string]: unknown }> {
  return request(
    `/matches/${matchId}/workflows/preflight${qs({
      source_job_id: options.sourceJobId || undefined,
      processing_profile: options.processingProfile,
    })}`,
    { signal }
  )
}

/** Start (or resume / reuse) the automated workflow. 409 WORKFLOW_PREFLIGHT_BLOCKED rejects with the preflight. */
export async function startWorkflow(matchId: string, body: Record<string, unknown>): Promise<WorkflowSubmitResult> {
  return request<WorkflowSubmitResult>(`/matches/${matchId}/workflows`, { method: 'POST', body: JSON.stringify(body) })
}

export async function fetchWorkflowStatusSignal(
  matchId: string,
  workflowId: string,
  signal?: AbortSignal
): Promise<WorkflowStatusView> {
  return request<WorkflowStatusView>(`/matches/${matchId}/workflows/${encodeURIComponent(workflowId)}`, { signal })
}

export async function retryWorkflow(matchId: string, workflowId: string): Promise<WorkflowStatusView> {
  return request<WorkflowStatusView>(`/matches/${matchId}/workflows/${encodeURIComponent(workflowId)}/retry`, {
    method: 'POST',
  })
}

export async function cancelWorkflow(matchId: string, workflowId: string): Promise<WorkflowStatusView> {
  return request<WorkflowStatusView>(`/matches/${matchId}/workflows/${encodeURIComponent(workflowId)}/cancel`, {
    method: 'POST',
  })
}

export async function fetchMatchOverviewSignal(
  matchId: string,
  options: { jobId?: string; proposalRunId?: string; includeVideoFreshness?: boolean } = {},
  signal?: AbortSignal
): Promise<MatchOverview> {
  return request<MatchOverview>(
    `/matches/${matchId}/overview${qs({
      job_id: options.jobId,
      proposal_run_id: options.proposalRunId,
      include_video_freshness: options.includeVideoFreshness,
    })}`,
    { signal }
  )
}

export interface ProposalRunRow {
  proposal_run_id: string
  job_id: string
  mode: 'UNASSISTED' | 'ASSISTED'
  config: Record<string, any>
  reconciliation_run_id?: string
  summary?: Record<string, any>
  created_at?: string
  integrity_status?: string
  freshness?: { status: 'CURRENT' | 'STALE'; changed_dependencies: string[] }
}

export async function fetchProposalRuns(matchId: string, jobId: string): Promise<{ runs: ProposalRunRow[] }> {
  return request(`/matches/${matchId}/jobs/${jobId}/identity/grouping-proposals/runs`)
}

export interface ProposalGroupRow {
  proposal_group_id: string
  proposal_label: string
  kind: string
  status: 'PROPOSED' | 'REVIEW_REQUIRED'
  effective_status: 'PROPOSED' | 'REVIEW_REQUIRED' | 'STALE'
  review_flags: string[]
  member_count: number
  machine_proposed_member_count: number
  authoritative_identity_ids: string[]
  genuine_gaps: Array<{ from: string; to: string; genuine_gap_seconds: number | null }>
  tracklet_ids: string[]
}

/** Server-paginated proposal groups (machine status filter applied server-side). */
export async function fetchProposalGroups(
  matchId: string,
  proposalRunId: string,
  options: { status?: string; limit?: number; offset?: number } = {},
  signal?: AbortSignal
): Promise<{ total: number; limit: number; offset: number; groups: ProposalGroupRow[]; unresolved_tracklets: number;
  freshness: { status: 'CURRENT' | 'STALE'; changed_dependencies: string[] } }> {
  return request(
    `/matches/${matchId}/identity/grouping-proposals/runs/${encodeURIComponent(proposalRunId)}/groups${qs({
      status: options.status,
      limit: options.limit,
      offset: options.offset,
    })}`,
    { signal }
  )
}

export async function fetchProposalRelationships(
  matchId: string,
  proposalRunId: string,
  options: { trackletId?: string; decision?: string; limit?: number; offset?: number } = {}
): Promise<{ total: number; limit: number; offset: number; extended: boolean; relationships: Array<Record<string, any>> }> {
  return request(
    `/matches/${matchId}/identity/grouping-proposals/runs/${encodeURIComponent(proposalRunId)}/relationships${qs({
      tracklet_id: options.trackletId,
      decision: options.decision,
      limit: options.limit,
      offset: options.offset,
    })}`
  )
}

export interface IdentityJobRow {
  identity_job_id: string
  job_type: string
  status: string
  terminal: boolean
  progress_pct: number | null
  current_stage: string | null
  error_message: string | null
  created_at?: string
  completed_at?: string | null
  configuration?: Record<string, any>
  result?: Record<string, any> | null
}

export async function fetchIdentityJobs(matchId: string): Promise<IdentityJobRow[]> {
  const res: any = await request(`/matches/${matchId}/identity/jobs`)
  const rows = Array.isArray(res) ? res : res?.jobs || []
  return rows as IdentityJobRow[]
}

export async function recoverIdentityProjections(
  matchId: string,
  reviewer: string
): Promise<Record<string, any>> {
  return request(`/matches/${matchId}/identity/recovery`, {
    method: 'POST',
    body: JSON.stringify({ action: 'rebuild_projections', reviewer }),
  })
}

export async function fetchVerifiedReferences(matchId: string): Promise<IdentityReviewRecord[]> {
  const data = await request<any>(`/matches/${matchId}/verified-references`)
  return Array.isArray(data) ? data : data.verified_players || data.verified_references || []
}

// ---------------------------------------------------------------------------
// 8. Match Input Intelligence & Pre-Processing (Prompt 04)
// ---------------------------------------------------------------------------

export async function triggerInputAnalysis(
  matchId: string,
  payload?: { max_sampled_frames?: number; max_preview_width?: number; sync?: boolean }
): Promise<{
  ok: boolean
  match_id: string
  job_id: string
  analysis_id: string
  status: string
  current_stage: string
  message: string
}> {
  return request(`/matches/${matchId}/input-analysis`, {
    method: 'POST',
    body: JSON.stringify(payload || {}),
  })
}

export async function fetchInputAnalysisOverview(
  matchId: string
): Promise<InputAnalysisOverviewResponse> {
  return request<InputAnalysisOverviewResponse>(`/matches/${matchId}/input-analysis`)
}

export async function fetchInputAnalysisRun(
  matchId: string,
  analysisId: string
): Promise<InputAnalysisBundle> {
  return request<InputAnalysisBundle>(`/matches/${matchId}/input-analysis/${analysisId}`)
}

export function getPreprocessingAssetUrl(
  matchId: string,
  analysisId: string,
  relSubpath: string
): string {
  return `${BASE_URL}/matches/${matchId}/input-analysis/${analysisId}/asset/${relSubpath}`
}

export async function fetchOperatorKnowledge(matchId: string): Promise<OperatorKnowledge> {
  return request<OperatorKnowledge>(`/matches/${matchId}/knowledge`)
}

export async function updateOperatorKnowledge(
  matchId: string,
  payload: { operator_notes?: string; roster?: Array<Record<string, any>> }
): Promise<OperatorKnowledge> {
  return request<OperatorKnowledge>(`/matches/${matchId}/knowledge`, {
    method: 'PUT',
    body: JSON.stringify(payload),
  })
}

// ---------------------------------------------------------------------------
// 9. Roster, Candidate Generation & Player Analytics (Prompt 06)
// ---------------------------------------------------------------------------

export async function fetchRoster(matchId: string): Promise<RosterManifest> {
  return request<RosterManifest>(`/matches/${matchId}/roster`)
}

export async function updateTeam(
  matchId: string,
  teamId: string,
  payload: { team_name?: string; side?: string; kit_info?: string; reference_asset_ids?: string[] }
): Promise<TeamRecord> {
  return request<TeamRecord>(`/matches/${matchId}/teams/${teamId}`, {
    method: 'PUT',
    body: JSON.stringify(payload),
  })
}

export async function createPlayer(
  matchId: string,
  payload: {
    team_id: string
    player_name: string
    jersey_number?: string
    position?: string
    reference_asset_ids?: string[]
    notes?: string
  }
): Promise<{ player: PlayerRecord; jersey_conflicts: any[] }> {
  return request(`/matches/${matchId}/players`, {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function updatePlayer(
  matchId: string,
  playerId: string,
  payload: {
    team_id?: string
    player_name?: string
    jersey_number?: string
    position?: string
    reference_asset_ids?: string[]
    notes?: string
    status?: 'active' | 'archived'
  }
): Promise<{ player: PlayerRecord; jersey_conflicts: any[] }> {
  return request(`/matches/${matchId}/players/${playerId}`, {
    method: 'PUT',
    body: JSON.stringify(payload),
  })
}

export async function associatePlayerReference(
  matchId: string,
  playerId: string,
  assetId: string
): Promise<{ player: PlayerRecord; jersey_conflicts: any[] }> {
  return request(`/matches/${matchId}/players/${playerId}/references`, {
    method: 'POST',
    body: JSON.stringify({ asset_id: assetId }),
  })
}

export async function archivePlayer(matchId: string, playerId: string) {
  return request(`/matches/${matchId}/players/${playerId}`, { method: 'DELETE' })
}

export interface IdentityGenerationJobStatus {
  identity_generation_job_id: string
  match_id: string
  source_job_id?: string | null
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled' | string
  terminal: boolean
  progress_pct?: number | null
  current_stage?: string | null
  error_message?: string | null
  status_url?: string
  result?: any
  outcome?: string
}

export interface IdentityGenerationWaitOptions {
  pollIntervalMs?: number
  timeoutMs?: number
  onProgress?: (status: IdentityGenerationJobStatus) => void
}

export async function fetchIdentityGenerationJob(
  matchId: string,
  identityJobId: string
): Promise<IdentityGenerationJobStatus> {
  return request<IdentityGenerationJobStatus>(`/matches/${matchId}/identity/jobs/${identityJobId}`)
}

/**
 * Poll a background identity-generation job until it is terminal. Resolves with the job's result (same
 * `manifest` / `tracklets_index` keys the synchronous endpoint returned) only when status is `completed`;
 * rejects on `failed`/`cancelled` or timeout. Never resolves early on HTTP 202.
 */
export async function waitForIdentityGenerationJob(
  matchId: string,
  identityJobId: string,
  options: IdentityGenerationWaitOptions = {}
): Promise<any> {
  return waitForIdentityJob(matchId, identityJobId, options)
}

/** Generic poller for any persistent identity job (`igj_` generation or `irj_` reconciliation). */
export async function waitForIdentityJob(
  matchId: string,
  identityJobId: string,
  options: IdentityGenerationWaitOptions = {}
): Promise<any> {
  const interval = options.pollIntervalMs ?? 1500
  const deadline = Date.now() + (options.timeoutMs ?? 2 * 60 * 60 * 1000)
  for (;;) {
    const status = await fetchIdentityGenerationJob(matchId, identityJobId)
    options.onProgress?.(status)
    if (status.status === 'completed') {
      if (!status.result) {
        throw new Error(`Identity job ${identityJobId} completed without a result summary.`)
      }
      return { ...status.result, identity_generation_job: status }
    }
    if (status.terminal || status.status === 'failed' || status.status === 'cancelled') {
      throw new Error(
        status.error_message || `Identity job ${identityJobId} ended with status ${status.status}.`
      )
    }
    if (Date.now() >= deadline) {
      throw new Error(`Timed out waiting for identity job ${identityJobId}.`)
    }
    await new Promise((resolve) => setTimeout(resolve, interval))
  }
}

export async function generateMatchIdentity(
  matchId: string,
  payload?: {
    job_id?: string
    extract_crops?: boolean
    max_crops_per_track?: number
    min_appearance_similarity?: number
  },
  options?: IdentityGenerationWaitOptions
): Promise<any> {
  // Task 3.1: the endpoint now returns HTTP 202 with a persistent job; wait for completion so existing pages
  // keep their "resolved = generation finished" semantics. A legacy synchronous body is returned unchanged.
  const res: any = await request(`/matches/${matchId}/identity/generate`, {
    method: 'POST',
    body: JSON.stringify(payload || {}),
  })
  if (!res || !res.identity_generation_job_id) return res
  return waitForIdentityGenerationJob(matchId, res.identity_generation_job_id, options)
}

export async function fetchJobLineage(matchId: string, jobId: string): Promise<any> {
  return request<any>(`/matches/${matchId}/jobs/${jobId}/lineage`)
}

export async function fetchCanonicalPlayerMapping(
  matchId: string,
  jobId?: string | null
): Promise<CanonicalPlayerMappingResponse> {
  const qs = jobId ? `?job_id=${encodeURIComponent(jobId)}` : ''
  return request<CanonicalPlayerMappingResponse>(`/matches/${matchId}/canonical-players${qs}`)
}

export async function fetchIdentitySummary(
  matchId: string,
  jobId?: string | null
): Promise<IdentityWorkspaceSummary> {
  const qs = jobId ? `?job_id=${encodeURIComponent(jobId)}` : ''
  return request<IdentityWorkspaceSummary>(`/matches/${matchId}/identity/summary${qs}`)
}

export async function fetchCanonicalPlayerDetail(
  matchId: string,
  jobId: string,
  playerId: string
): Promise<CanonicalPlayerDetailResponse> {
  return request<CanonicalPlayerDetailResponse>(
    `/matches/${matchId}/jobs/${encodeURIComponent(jobId)}/identity/player/${encodeURIComponent(playerId)}`
  )
}

export async function generateJobAnnotatedVideo(
  matchId: string,
  jobId: string,
  payload?: { force?: boolean; scale?: number }
): Promise<{
  ok: boolean
  generated: boolean
  match_id: string
  job_id: string
  message: string
  annotated_video: AnnotatedVideoInfo
}> {
  return request(`/matches/${matchId}/jobs/${jobId}/annotated-video`, {
    method: 'POST',
    body: JSON.stringify(payload || {}),
  })
}

export async function fetchIdentityMemorySummary(matchId: string): Promise<IdentityMemorySummary> {
  return request<IdentityMemorySummary>(`/matches/${matchId}/identity-memory`)
}

export async function fetchPlayerIdentityMemorySummary(
  matchId: string,
  playerId: string
): Promise<Record<string, any>> {
  return request<Record<string, any>>(`/matches/${matchId}/identity-memory/players/${playerId}`)
}

export async function runJobReconciliation(
  matchId: string,
  jobId: string,
  payload: ReconciliationRunRequest,
  options?: IdentityGenerationWaitOptions
): Promise<ReconciliationRunResponse> {
  // Phase 3C: the endpoint returns HTTP 202 with a persistent reconciliation job; resolve only once the run is
  // published (same `manifest` / `run_metrics` / `idempotent_reuse` keys as before). Legacy bodies pass through.
  const res: any = await request(`/matches/${matchId}/jobs/${jobId}/identity/reconciliation`, {
    method: 'POST',
    body: JSON.stringify(payload),
  })
  if (!res || !res.reconciliation_job_id) return res as ReconciliationRunResponse
  return (await waitForIdentityJob(matchId, res.reconciliation_job_id, options)) as ReconciliationRunResponse
}

export async function fetchReconciliationStatus(
  matchId: string,
  jobId: string,
  runId?: string
): Promise<ReconciliationStatusResponse> {
  const qs = runId ? `?run_id=${encodeURIComponent(runId)}` : ''
  return request<ReconciliationStatusResponse>(
    `/matches/${matchId}/jobs/${jobId}/identity/reconciliation/status${qs}`
  )
}

export async function fetchReconciliationCandidates(
  matchId: string,
  jobId: string,
  params?: {
    run_id?: string
    tracklet_id?: string
    candidate_type?: string
    review_status?: string
    eligible_only?: boolean
    has_conflict?: boolean
    limit?: number
    offset?: number
  }
): Promise<ReconciliationCandidatesResponse> {
  const search = new URLSearchParams()
  if (params?.run_id) search.set('run_id', params.run_id)
  if (params?.tracklet_id) search.set('tracklet_id', params.tracklet_id)
  if (params?.candidate_type && params.candidate_type !== 'all') {
    search.set('candidate_type', params.candidate_type)
  }
  if (params?.review_status && params.review_status !== 'all') {
    search.set('review_status', params.review_status)
  }
  if (typeof params?.eligible_only === 'boolean') {
    search.set('eligible_only', String(params.eligible_only))
  }
  if (typeof params?.has_conflict === 'boolean') {
    search.set('has_conflict', String(params.has_conflict))
  }
  if (typeof params?.limit === 'number') search.set('limit', String(params.limit))
  if (typeof params?.offset === 'number') search.set('offset', String(params.offset))
  const qs = search.toString() ? `?${search.toString()}` : ''
  return request<ReconciliationCandidatesResponse>(
    `/matches/${matchId}/jobs/${jobId}/identity/reconciliation/candidates${qs}`
  )
}

export async function fetchReconciliationCandidateDetail(
  matchId: string,
  jobId: string,
  candidateId: string,
  runId?: string
): Promise<ReconciliationCandidateDetailResponse> {
  const qs = runId ? `?run_id=${encodeURIComponent(runId)}` : ''
  return request<ReconciliationCandidateDetailResponse>(
    `/matches/${matchId}/jobs/${jobId}/identity/reconciliation/candidates/${encodeURIComponent(candidateId)}${qs}`
  )
}

export async function fetchEvidenceSamples(
  matchId: string,
  jobId: string,
  params?: { tracklet_id?: string; offset?: number; limit?: number }
): Promise<EvidenceSamplesResponse> {
  const search = new URLSearchParams()
  if (params?.tracklet_id) search.set('tracklet_id', params.tracklet_id)
  if (typeof params?.offset === 'number') search.set('offset', String(params.offset))
  if (typeof params?.limit === 'number') search.set('limit', String(params.limit))
  const qs = search.toString() ? `?${search.toString()}` : ''
  return request<EvidenceSamplesResponse>(
    `/matches/${matchId}/jobs/${jobId}/identity/evidence-samples${qs}`
  )
}

export async function fetchEvidenceContactSheets(
  matchId: string,
  jobId: string,
  params?: { offset?: number; limit?: number }
): Promise<EvidenceContactSheetsResponse> {
  const search = new URLSearchParams()
  if (typeof params?.offset === 'number') search.set('offset', String(params.offset))
  if (typeof params?.limit === 'number') search.set('limit', String(params.limit))
  const qs = search.toString() ? `?${search.toString()}` : ''
  return request<EvidenceContactSheetsResponse>(
    `/matches/${matchId}/jobs/${jobId}/identity/evidence-contact-sheets${qs}`
  )
}

export async function fetchContextSnapshots(
  matchId: string,
  jobId: string
): Promise<ContextSnapshotsResponse> {
  return request<ContextSnapshotsResponse>(`/matches/${matchId}/jobs/${jobId}/context-snapshots`)
}

export async function fetchReviewHistory(matchId: string, jobId?: string): Promise<ReviewAuditEvent[]> {
  const qs = jobId ? `?job_id=${encodeURIComponent(jobId)}` : ''
  return request<ReviewAuditEvent[]>(`/matches/${matchId}/reviews/history${qs}`)
}

export async function fetchPlayerAnalytics(matchId: string, jobId?: string): Promise<MatchPlayerAnalytics | null> {
  try {
    const qs = jobId ? `?job_id=${encodeURIComponent(jobId)}` : ''
    return await request<MatchPlayerAnalytics>(`/matches/${matchId}/player-analytics${qs}`)
  } catch (err) {
    if (err instanceof ApiError && err.status === 404) {
      return null
    }
    throw err
  }
}

export const api = {
  getHealth: fetchHealth,
  fetchHealth,
  getSystemCapabilities: fetchSystemCapabilities,
  fetchSystemCapabilities,
  getPipelines: fetchPipelines,
  fetchPipelines,
  getDashboardStats: fetchDashboardStats,
  fetchDashboardStats,
  getMatches: () => fetchMatches().then((r) => r.matches),
  fetchMatches,
  getMatch: fetchMatch,
  fetchMatch,
  createMatch,
  deleteMatch,
  uploadMatchVideo,
  startPipelineProcessing,
  processMatch: startPipelineProcessing,
  getMatchJobs: fetchMatchJobs,
  fetchMatchJobs,
  getJobDetail: fetchJobDetail,
  fetchJobDetail,
  getReferenceCategories: fetchReferenceCategories,
  fetchReferenceCategories,
  getReferenceImages: fetchReferenceImages,
  fetchReferenceImages,
  listReferenceImages: (matchId: string, filters?: any) =>
    fetchReferenceImages(matchId, typeof filters === 'string' ? { category: filters } : filters).then(
      (r) => r.images
    ),
  uploadReferenceImage,
  deleteReferenceImage,
  getAnalysisSummary: fetchAnalysisSummary,
  fetchAnalysisSummary,
  getMatchAnalysis: fetchAnalysisSummary,
  getTracklets: fetchTracklets,
  fetchTracklets,
  listMatchTracklets: fetchTracklets,
  getMatchReviews: fetchMatchReviews,
  fetchMatchReviews,
  submitIdentityReview,
  fetchVerifiedReferences,
  getVerifiedReferences: fetchVerifiedReferences,
  generateJobAnnotatedVideo,
  fetchCanonicalPlayerMapping,
}

// ---------------------------------------------------------------------------
// Phase 9B: analytics, tracklet inspector, revision-pinned exports and run diagnostics (read-only routes)
// ---------------------------------------------------------------------------
export async function fetchMatchAnalytics(
  matchId: string,
  options: { jobId?: string | null; proposalRunId?: string | null } = {},
  signal?: AbortSignal
): Promise<MatchAnalytics> {
  return request<MatchAnalytics>(
    `/matches/${matchId}/analytics${qs({ job_id: options.jobId, proposal_run_id: options.proposalRunId })}`,
    { signal }
  )
}

export async function fetchTrackletInspection(
  matchId: string,
  jobId: string,
  trackletId: string,
  options: { proposalRunId?: string | null } = {},
  signal?: AbortSignal
): Promise<TrackletInspection> {
  return request<TrackletInspection>(
    `/matches/${matchId}/jobs/${encodeURIComponent(jobId)}/tracklets/${encodeURIComponent(trackletId)}/inspect${qs({
      proposal_run_id: options.proposalRunId,
    })}`,
    { signal }
  )
}

export async function fetchExportCatalog(matchId: string, signal?: AbortSignal): Promise<ExportCatalog> {
  return request<ExportCatalog>(`/matches/${matchId}/exports`, { signal })
}

export interface ExportPageQuery {
  jobId?: string | null
  proposalRunId?: string | null
  limit?: number
  offset?: number
  canonicalIdentityIds?: string[]
  startSeconds?: number | null
  endSeconds?: number | null
}

/** Query string of one export page (repeated canonical_identity_id for selected players). */
export function exportPageQuery(q: ExportPageQuery): string {
  const search = new URLSearchParams()
  const put = (k: string, v: unknown) => {
    if (v !== undefined && v !== null && v !== '') search.append(k, String(v))
  }
  put('job_id', q.jobId)
  put('proposal_run_id', q.proposalRunId)
  put('limit', q.limit)
  put('offset', q.offset)
  for (const id of q.canonicalIdentityIds || []) put('canonical_identity_id', id)
  put('start_seconds', q.startSeconds)
  put('end_seconds', q.endSeconds)
  const text = search.toString()
  return text ? `?${text}` : ''
}

export async function fetchExportPage(
  matchId: string,
  dataset: string,
  query: ExportPageQuery,
  signal?: AbortSignal
): Promise<ExportPage> {
  return request<ExportPage>(`/matches/${matchId}/exports/${encodeURIComponent(dataset)}${exportPageQuery(query)}`, {
    signal,
  })
}

export async function fetchRunDiagnostics(
  matchId: string,
  jobId: string,
  options: { proposalRunId?: string | null } = {},
  signal?: AbortSignal
): Promise<RunDiagnostics> {
  return request<RunDiagnostics>(
    `/matches/${matchId}/jobs/${encodeURIComponent(jobId)}/diagnostics${qs({ proposal_run_id: options.proposalRunId })}`,
    { signal }
  )
}

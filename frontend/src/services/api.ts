// frontend/src/services/api.ts
import type {
  AnalysisSummary,
  DashboardStats,
  IdentityReviewRecord,
  Match,
  PipelineDefinition,
  ProcessingJob,
  ReferenceCategory,
  ReferenceImage,
  Tracklet,
} from '@/types'

const BASE_URL = import.meta.env.VITE_API_URL || '/api'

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
    let errorDetail = response.statusText
    try {
      const errJson = await response.json()
      errorDetail = errJson.detail || errJson.message || errorDetail
    } catch {
      // ignore
    }
    throw new Error(errorDetail || `Request failed with status ${response.status}`)
  }

  return response.json()
}

// ---------------------------------------------------------------------------
// 1. System & Pipelines
// ---------------------------------------------------------------------------

export async function fetchHealth() {
  return request<{ ok: boolean; service: string; version: string; pipelines_available: number }>('/health')
}

export async function fetchPipelines(): Promise<PipelineDefinition[]> {
  const data = await request<any>('/pipelines')
  const rawList = Array.isArray(data) ? data : data.pipelines || []
  return rawList.map((p: any) => ({
    id: p.pipeline_id || p.id,
    name: p.name,
    version: p.version,
    status: p.status || 'Available',
    verified: Boolean(p.verified),
    description: p.description,
    supported_conditions: p.supported_conditions || [],
    recommended_for: p.recommended_for || '',
    parameters: Object.entries(p.default_parameters || {}).map(([key, val]) => ({
      key,
      name: key.replace(/_/g, ' ').toUpperCase(),
      type: typeof val === 'number' ? 'number' : 'text',
      default: val,
    })),
    input_requirements: p.input_requirements || [],
    output_capabilities: p.output_capabilities || [],
    is_default: Boolean(p.is_default),
  }))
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
  const matches: Match[] = rawList.map((m: any) => ({
    ...m,
    identification_conditions: m.identification_conditions || m.player_identification_conditions || 'Standard Jerseys',
    video_uploaded: m.video_uploaded ?? Boolean(m.video_path),
  }))
  return { matches, total: matches.length }
}

export async function fetchMatch(matchId: string): Promise<Match> {
  const res = await request<any>(`/matches/${matchId}`)
  const raw = res.match || res
  return {
    ...raw,
    identification_conditions: raw.identification_conditions || raw.player_identification_conditions || 'Standard Jerseys',
    video_uploaded: raw.video_uploaded ?? Boolean(raw.video_path),
  }
}

export async function createMatch(payload: any): Promise<{ ok: boolean; match_id: string; message: string }> {
  return request<{ ok: boolean; match_id: string; message: string }>('/matches', {
    method: 'POST',
    body: JSON.stringify({
      ...payload,
      player_identification_conditions: payload.identification_conditions || payload.player_identification_conditions || 'Standard Jerseys',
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
): Promise<{ ok: boolean; filename: string; file_size_mb: number; path: string; frames?: number; duration_s?: number; fps?: number }> {
  const formData = new FormData()
  formData.append('video', file)

  const res = await request<any>(
    `/matches/${matchId}/video`,
    {
      method: 'POST',
      body: formData,
    }
  )

  return {
    ok: res.ok,
    filename: res.video_filename || file.name,
    file_size_mb: res.file_size_mb || Math.round((file.size / (1024 * 1024)) * 100) / 100,
    path: res.video_path || '',
    frames: res.frames,
    duration_s: res.duration_s,
    fps: res.fps,
  }
}

export async function startPipelineProcessing(
  matchId: string,
  payload: { pipeline_id: string; parameters?: Record<string, any> }
): Promise<{ ok: boolean; job_id: string; status: string }> {
  return request(`/matches/${matchId}/process`, {
    method: 'POST',
    body: JSON.stringify(payload),
  })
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

export async function fetchReferenceCategories(): Promise<ReferenceCategory[]> {
  const data = await request<any>('/reference-categories')
  return Array.isArray(data) ? data : data.categories || []
}

export async function fetchReferenceImages(
  matchId: string,
  filters?: { category?: string; team?: string; search?: string }
): Promise<{ images: ReferenceImage[]; total: number }> {
  const params = new URLSearchParams()
  if (filters?.category && filters.category !== 'All') params.append('category', filters.category)
  if (filters?.team && filters.team !== 'All') params.append('team', filters.team)
  if (filters?.search) params.append('search', filters.search)

  const qs = params.toString() ? `?${params.toString()}` : ''
  const data = await request<any>(`/matches/${matchId}/reference-images${qs}`)
  const images = Array.isArray(data) ? data : data.images || []
  return { images, total: images.length }
}

export async function uploadReferenceImages(
  matchId: string,
  formData: FormData
): Promise<{ ok: boolean; saved_images: any[]; count: number }> {
  return request(`/matches/${matchId}/reference-images`, {
    method: 'POST',
    body: formData,
  })
}

export async function deleteReferenceImage(arg1: string, arg2?: string): Promise<{ ok: boolean; message: string }> {
  const imageId = arg2 || arg1
  return request<{ ok: boolean; message: string }>(`/reference-images/${imageId}`, {
    method: 'DELETE',
  })
}

export async function fetchTeamReferenceImages(
  teamName: string
): Promise<{ team: string; images: ReferenceImage[]; total: number }> {
  const data = await request<any>(`/teams/${encodeURIComponent(teamName)}/reference-images`)
  const images = Array.isArray(data) ? data : data.images || []
  return { team: teamName, images, total: images.length }
}

// ---------------------------------------------------------------------------
// 6. Analysis Workspace & Tracklets
// ---------------------------------------------------------------------------

export async function fetchAnalysisSummary(matchId: string): Promise<AnalysisSummary> {
  return request<AnalysisSummary>(`/matches/${matchId}/analysis`)
}

export async function fetchTracklets(
  matchId: string,
  filters?: { status?: string; team?: string; embedding_filter?: string }
): Promise<{ tracklets: Tracklet[]; total: number }> {
  const params = new URLSearchParams()
  if (filters?.status && filters.status !== 'All') params.append('status', filters.status)
  if (filters?.team && filters.team !== 'All') params.append('team', filters.team)
  if (filters?.embedding_filter && filters.embedding_filter !== 'All') {
    params.append('embedding_filter', filters.embedding_filter)
  }

  const qs = params.toString() ? `?${params.toString()}` : ''
  const data = await request<any>(`/matches/${matchId}/tracklets${qs}`)
  const tracklets = Array.isArray(data) ? data : data.tracklets || []
  return { tracklets, total: tracklets.length }
}

export async function fetchTrackletDetail(matchId: string, trackId: number): Promise<Tracklet> {
  const data = await request<any>(`/matches/${matchId}/tracklets/${trackId}`)
  return data.tracklet || data
}

// ---------------------------------------------------------------------------
// 7. Human Identity Review
// ---------------------------------------------------------------------------

export async function fetchMatchReviews(matchId: string): Promise<IdentityReviewRecord[]> {
  const data = await request<any>(`/matches/${matchId}/reviews`)
  return Array.isArray(data) ? data : data.reviews || []
}

export async function submitIdentityReview(
  matchId: string,
  payload: {
    track_id: number
    decision: 'confirm' | 'reject' | 'manual_assign' | 'unresolved'
    assigned_player_id?: string
    assigned_player_name?: string
    confidence_rating?: number
    reviewer_notes?: string
    reviewer?: string
  }
): Promise<{ ok: boolean; message: string; track_id: number; decision: string }> {
  return request(`/matches/${matchId}/reviews`, {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function fetchVerifiedReferences(matchId: string): Promise<IdentityReviewRecord[]> {
  const data = await request<any>(`/matches/${matchId}/verified-references`)
  return Array.isArray(data) ? data : data.verified_references || []
}

// Comprehensive API object with both sets of naming conventions
export const api = {
  getHealth: fetchHealth,
  fetchHealth,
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
  processMatch: (matchId: string, payload: any) => startPipelineProcessing(matchId, payload),
  getMatchJobs: fetchMatchJobs,
  fetchMatchJobs,
  getJobDetail: fetchJobDetail,
  fetchJobDetail,
  getReferenceCategories: fetchReferenceCategories,
  fetchReferenceCategories,
  getReferenceImages: fetchReferenceImages,
  fetchReferenceImages,
  listReferenceImages: (matchId: string, filters?: any) =>
    fetchReferenceImages(matchId, typeof filters === 'string' ? { category: filters } : filters).then((r) => r.images),
  uploadReferenceImage: (matchId: string, formData: FormData) => uploadReferenceImages(matchId, formData),
  uploadReferenceImages,
  deleteReferenceImage,
  fetchTeamReferenceImages,
  getAnalysisSummary: fetchAnalysisSummary,
  fetchAnalysisSummary,
  getMatchAnalysis: fetchAnalysisSummary,
  getTracklets: fetchTracklets,
  fetchTracklets,
  listMatchTracklets: (matchId: string, filters?: any) => fetchTracklets(matchId, filters),
  getTrackletDetail: fetchTrackletDetail,
  fetchTrackletDetail,
  getMatchReviews: fetchMatchReviews,
  fetchMatchReviews,
  submitIdentityReview,
  fetchVerifiedReferences,
  getVerifiedReferences: fetchVerifiedReferences,
}

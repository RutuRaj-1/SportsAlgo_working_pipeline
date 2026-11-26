// frontend/src/types/index.ts

export type CompetitionFormat =
  | 'Casual'
  | 'Friendly'
  | 'Training'
  | 'League'
  | 'Tournament'

export type PlayerIdentificationCondition =
  | 'Standard Jerseys'
  | 'Training Bibs'
  | 'Mixed Equipment'
  | 'No Standard Kit'
  | 'Unknown'

export type JerseyNumberVisibility =
  | 'Visible'
  | 'Partially Visible'
  | 'Not Visible'

export type MatchStatus =
  | 'created'
  | 'ready'
  | 'processing'
  | 'completed'
  | 'failed'

export interface Match {
  match_id: string
  name: string
  match_date: string
  venue?: string
  team_a: string
  team_b: string
  competition_format: CompetitionFormat
  identification_conditions: PlayerIdentificationCondition
  player_identification_conditions?: PlayerIdentificationCondition
  jersey_number_visibility: JerseyNumberVisibility
  roster_available: boolean | number
  reference_images_available?: boolean | number
  has_reference_images?: boolean | number
  reference_images_count?: number
  video_filename?: string
  video_path?: string
  video_size_mb?: number
  video_duration_s?: number
  video_fps?: number
  video_frames?: number
  video_uploaded?: boolean | number
  status: MatchStatus
  current_pipeline?: string
  created_at: string
  updated_at?: string
  jobs?: ProcessingJob[]
}

export type ReferenceCategory =
  | 'Team group photographs'
  | 'Jersey front photographs'
  | 'Jersey back photographs'
  | 'Shorts and kit photographs'
  | 'Training bib references'
  | 'Individual player photographs'
  | 'Jersey-number references'
  | 'Other reference images'

export interface ReferenceImage {
  image_id: string
  match_id: string
  team?: string
  player_name?: string
  jersey_number?: string
  category: ReferenceCategory
  description?: string
  tags?: string
  filename: string
  file_path: string
  file_size_kb?: number
  mime_type?: string
  created_at: string
}

export interface PipelineParameter {
  key: string
  name: string
  type: 'select' | 'number' | 'boolean'
  default: any
  options?: string[]
  min?: number
  max?: number
  step?: number
}

export interface PipelineDefinition {
  id: string
  name: string
  version: string
  status?: string
  verified?: boolean
  description: string
  supported_conditions: string[]
  recommended_for: string
  parameters: PipelineParameter[]
  input_requirements: string[]
  output_capabilities: string[]
  is_default: boolean
}

export interface ProcessingJob {
  job_id: string
  id?: string
  match_id: string
  pipeline_id: string
  pipeline_name: string
  status: 'queued' | 'running' | 'completed' | 'failed'
  progress_pct: number
  current_stage?: string
  config_json?: string
  logs_text?: string
  result_summary?: Record<string, any>
  started_at?: string
  ended_at?: string
  created_at: string
}

export interface DashboardStats {
  total_matches: number
  processing_jobs: number
  completed_analyses: number
  pending_identity_reviews: number
  verified_identities?: number
  recent_matches: Match[]
  recent_activity: any[]
}

export interface CandidateIdentity {
  player_id: string
  name: string
  team: string
  jersey: string
  confidence: number
  evidence_type: string
  supporting_evidence: string[]
  conflicting_evidence: string[]
}

export type HumanReviewDecision =
  | 'confirm'
  | 'reject'
  | 'manual_assign'
  | 'unresolved'

export interface Tracklet {
  track_id: number
  match_id: string
  start_frame: number
  end_frame: number
  duration_frames: number
  duration_seconds: number
  mean_crop_height: number
  embedding_quality: string
  embedding_status: 'valid' | 'skipped_low_res' | 'none'
  candidate_team?: string
  team_confidence: number
  detected_jersey_number: string
  jersey_confidence: number
  candidates: CandidateIdentity[]
  human_review_status: HumanReviewDecision | 'pending'
  reviewed_player?: string | null
  reviewer_notes?: string | null
  keyframes?: Array<{
    frame: number
    timestamp: string
    box: [number, number, number, number]
    conf: number
  }>
}

export interface AnalysisSummary {
  match_id: string
  match_name: string
  pipeline: string
  video_resolution: string
  fps: number
  total_frames: number
  total_detections: number
  valid_embeddings_count: number
  valid_embeddings_pct: number
  skipped_low_res_crops_count: number
  total_tracklets: number
  mean_track_length_frames: number
  team_separation: {
    team_a: { name: string; detected_player_tracks: number; average_confidence: number }
    team_b: { name: string; detected_player_tracks: number; average_confidence: number }
    referees: { count: number; average_confidence: number }
  }
  reviews: {
    confirmed: number
    rejected: number
    unresolved: number
    pending: number
  }
}

export interface IdentityReviewRecord {
  review_id: string
  match_id: string
  track_id: number
  decision: HumanReviewDecision
  assigned_player_id?: string
  assigned_player_name?: string
  confidence_rating: number
  reviewer_notes?: string
  reviewer: string
  created_at: string
}

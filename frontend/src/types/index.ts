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
  | 'queued'
  | 'processing'
  | 'completed'
  | 'failed'

export interface Match {
  match_id: string
  name: string
  match_date: string
  venue?: string | null
  team_a: string
  team_b: string
  competition_format: CompetitionFormat
  identification_conditions: PlayerIdentificationCondition
  player_identification_conditions?: PlayerIdentificationCondition
  jersey_number_visibility: JerseyNumberVisibility
  roster_available: boolean | number
  has_reference_images?: boolean | number
  reference_images_available?: boolean | number
  reference_images_count?: number
  jobs_count?: number
  video_filename?: string | null
  video_path?: string | null
  video_size_mb?: number | null
  video_duration_s?: number | null
  video_fps?: number | null
  video_frames?: number | null
  video_uploaded?: boolean | number
  status: MatchStatus
  current_pipeline?: string | null
  created_at: string
  updated_at?: string | null
}

export type ReferenceCategory =
  | 'Team group photographs'
  | 'Jersey front photographs'
  | 'Jersey back photographs'
  | 'Shorts and kit photographs'
  | 'Training bib references'
  | 'Individual player photographs'
  | 'Face close-ups'
  | 'Other match references'

export interface ReferenceImage {
  image_id: string
  match_id: string
  team?: string
  player_name?: string | null
  jersey_number?: string | null
  category: ReferenceCategory | string
  description?: string | null
  tags?: string | null
  file_name: string
  filename: string
  file_path: string
  file_size_bytes?: number
  file_size_kb?: number
  mime_type?: string | null
  created_at: string
}

export interface PipelineParameter {
  key: string
  name: string
  type: 'select' | 'number' | 'boolean' | 'text'
  default: string | number | boolean
  options?: string[]
  min?: number
  max?: number
  step?: number
}

export type PipelineRuntimeStatus =
  | 'Available'
  | 'Experimental'
  | 'Unavailable'
  | 'Planned'
  | 'Running'

export interface VerifiedCheckpoint {
  kind: 'detector' | 'reid'
  backend?: string
  family?: string
  backbone?: string
  filename: string
  relative_path: string
  size_bytes?: number
  size_mb: number
  exists?: boolean
  valid_nonzero?: boolean
  integrity_match?: boolean
  recommended?: boolean
}

export interface PipelineDefinition {
  id: string
  name: string
  version: string
  status: PipelineRuntimeStatus
  verified: boolean
  implemented_in_code: boolean
  execution_connected: boolean
  runtime_ready: boolean
  missing_requirements: string[]
  runtime_notes?: string[]
  available_detectors?: VerifiedCheckpoint[]
  available_reid_backends?: VerifiedCheckpoint[]
  description: string
  supported_conditions: string[]
  competition_formats?: string[]
  recommended_for: string
  default_parameters: Record<string, any>
  parameters: PipelineParameter[]
  input_requirements: string[]
  output_capabilities: string[]
  is_default: boolean
}

export interface LocalWeightFile {
  kind: 'detector' | 'reid'
  filename: string
  relative_path: string
  size_mb: number
  exists: boolean
}

export interface SystemCapabilities {
  hardware: {
    cuda_available: boolean
    device_name: string
    vram_total_gb: number
    configured_vram_cap_gb: number
    configured_vram_safety_margin_gb: number
    vram_warning: boolean
  }
  configured_defaults: {
    detector_backend: string
    player_model_path: string
    player_model_exists: boolean
    tracker_backend: string
    reid_backend: string
    reid_model_path: string
    reid_model_exists: boolean
    img_size: number
    player_conf: number
    nms_iou_thresh: number
    nms_conf_thresh: number
  }
  verified_detectors?: VerifiedCheckpoint[]
  verified_reid?: VerifiedCheckpoint[]
  hardware_profile?: Record<string, any>
  confirmed_local_weights: LocalWeightFile[]
  dependencies: Record<string, boolean>
  execution_status: {
    api_job_execution_connected: boolean
    cli_pipeline_implemented: boolean
    worker_queue_mode?: string
    note: string
  }
}

export interface ProcessingJob {
  job_id: string
  match_id: string
  job_type?: string
  pipeline_id: string
  pipeline_name: string
  status: 'queued' | 'running' | 'completed' | 'failed'
  progress_pct?: number | null
  current_stage?: string | null
  configuration?: string | null
  logs?: string | null
  logs_text?: string
  error_message?: string | null
  started_at?: string | null
  completed_at?: string | null
}

export interface JobEventRecord {
  timestamp: string
  event_type: string
  status: string
  message: string
  details?: Record<string, any> | null
}

export interface JobManifestResponse {
  match_id: string
  job_id: string
  job: ProcessingJob
  manifest?: Record<string, any> | null
  tracking_metrics?: Record<string, any> | null
}

export interface ActivityEvent {
  id: string
  type: 'pipeline_job' | 'review_action'
  title: string
  match_id: string
  timestamp?: string | null
  status: string
  current_stage?: string | null
  progress_pct?: number
  details?: string | null
}

export interface DashboardStats {
  total_matches: number
  uploaded_videos: number
  processing_jobs: number
  completed_analyses: number
  completed_jobs: number
  failed_jobs: number
  pending_identity_reviews: number
  recent_matches: Match[]
  recent_activity: ActivityEvent[]
}

export interface SupportingReferencePreview {
  asset_id: string
  filename?: string | null
  url: string
}

export interface TrackletCrop {
  crop_id: string
  tracklet_id: string
  slot: string
  frame_id: number
  video_timestamp_s?: number | null
  crop_width: number
  crop_height: number
  relative_path?: string | null
  url?: string | null
  extraction_status: string
}

export interface CandidateIdentity {
  candidate_id?: string
  player_id: string
  name: string
  team: string
  jersey?: string
  roster_jersey?: string
  confidence?: number
  similarity_score?: number | null
  appearance_similarity_mean?: number | null
  appearance_similarity_max?: number | null
  appearance_similarity_spread?: number | null
  comparison_modes?: string[]
  valid_reference_count?: number
  evidence_type: string
  supporting_evidence: string[]
  conflicting_evidence: string[]
  available_evidence_components?: string[]
  missing_evidence_components?: string[]
  supporting_references?: SupportingReferencePreview[]
  candidate_rank?: number
  ambiguity_flag?: boolean
  previously_rejected?: boolean
}

export type HumanReviewAction =
  | 'confirm'
  | 'reject'
  | 'manual_assign'
  | 'mark_unknown'
  | 'unresolved'
  | 'defer'
  | 'reassign'

export interface HumanReviewSubmitPayload {
  track_id: number
  action: HumanReviewAction
  job_id?: string
  candidate_id?: string
  assigned_player_id?: string
  assigned_player_name?: string
  confidence?: number
  notes?: string
  reviewer?: string
  acknowledge_overlap?: boolean
}

export interface TrackletLineageSummary {
  lineage_available: boolean
  stage_6_method?: string | null
  stage_5_track_ids: number[]
  stage_3_forward_ids: number[]
  stage_4_backward_ids: number[]
  stage_5_methods: string[]
}

export interface TrackletRef {
  job_id: string
  tracklet_id: string
  source_stage: string
  source_track_id: number
  lineage?: TrackletLineageSummary
}

export interface Tracklet {
  tracklet_id?: string
  track_id: number
  original_track_id?: number
  match_id: string
  job_id?: string
  tracklet_ref?: TrackletRef
  canonical_player_id?: string | null
  lineage?: TrackletLineageSummary
  start_frame: number
  end_frame: number
  first_timestamp_s?: number | null
  last_timestamp_s?: number | null
  duration_frames: number
  span_frames?: number
  duration_seconds: number
  observed_duration_s?: number | null
  first_to_last_span_s?: number | null
  internal_gap_count?: number
  total_gap_frames?: number
  mean_crop_height?: number | null
  embedding_quality?: string | null
  embedding_status?: 'valid' | 'limited' | 'skipped_low_res' | 'none' | 'unknown'
  valid_embedding_count?: number
  embedding_coverage_ratio?: number
  candidate_team?: string | null
  team_confidence?: number | null
  detected_jersey_number?: string | null
  jersey_confidence?: number | null
  crops?: TrackletCrop[]
  candidates: CandidateIdentity[]
  ambiguity_detected?: boolean
  missing_evidence?: string[]
  lifecycle_state?: string
  review_status?: string
  human_review_status: string
  assigned_player_id?: string | null
  confirmed_player_name?: string | null
  confirmed_team_name?: string | null
  reviewer?: string | null
  reviewed_at?: string | null
  reviewer_notes?: string | null
  temporal_conflict_warning?: boolean
}

export interface AnalysisSummary {
  match_id: string
  job_id?: string | null
  pipeline_used: string
  identity_initialized?: boolean
  lineage_available?: boolean
  total_detections: number
  total_frames: number
  video_resolution?: string
  fps: number
  total_tracklets: number
  persistent_tracks_count: number
  valid_embeddings_count: number
  skipped_low_res_crops_count: number
  valid_embeddings_pct: number
  mean_track_length_frames: number
  mean_track_length_seconds: number
  team_a_name: string
  team_b_name: string
  reviews: {
    confirmed: number
    pending: number
  }
  tracking_metrics?: Record<string, any> | null
  manifest?: Record<string, any> | null
  scientific_integrity?: {
    ground_truth_labels_available: boolean
    accuracy_metrics: string
    hallucination_prevention_mode: string
    global_reconciliation_mode: string
  }
}

export interface IdentityReviewRecord {
  review_id?: string
  match_id?: string
  track_id: number
  action: HumanReviewAction
  assigned_player_id?: string | null
  assigned_player_name?: string | null
  confidence?: number
  notes?: string | null
  reviewer?: string
  created_at: string
}

// ---------------------------------------------------------------------------
// Prompt 04: Match Input Intelligence & Pre-Processing Types
// ---------------------------------------------------------------------------

export type ReadinessState =
  | 'READY'
  | 'PARTIALLY_READY'
  | 'INSUFFICIENT_INFORMATION'
  | 'BLOCKED'
  | 'NEEDS_OPERATOR_REVIEW'

export interface ValidationFinding {
  code: string
  severity: 'blocking' | 'warning' | 'info'
  category: string
  message: string
  blocks_video_processing: boolean
  blocks_reference_workflows: boolean
  asset_id?: string | null
  recommended_action?: string | null
}

export interface ConditionProfileSummary {
  selected_condition: string
  profile_title: string
  summary: string
  expected_reference_categories: string[]
  present_reference_categories: string[]
  missing_recommended_categories: string[]
  guidance_notes: string[]
}

export interface ContextAnalysisResult {
  match_id: string
  match_name: string
  team_a: string
  team_b: string
  competition_format: string
  identification_conditions: string
  jersey_number_visibility?: string | null
  roster_available: boolean
  operator_notes_available: boolean
  operator_notes_length: number
  team_references_count: number
  player_references_count: number
  jersey_number_entries_count: number
  missing_optional_information: string[]
  condition_profile: ConditionProfileSummary
  findings: ValidationFinding[]
}

export interface ReferenceItemInspection {
  asset_id: string
  original_filename: string
  relative_path: string
  preview_relative_path?: string | null
  category: string
  bucket: string
  normalized_group: string
  team?: string | null
  player_name?: string | null
  jersey_number?: string | null
  description?: string | null
  tags?: string | null
  file_exists: boolean
  readable: boolean
  width?: number | null
  height?: number | null
  aspect_ratio?: number | null
  image_format?: string | null
  mime_type?: string | null
  file_size_bytes: number
  sha256?: string | null
  mean_brightness?: number | null
  contrast_std?: number | null
  sharpness_laplacian_var?: number | null
  exposure_flag?: string | null
  sharpness_flag?: string | null
  image_level_rgb_mean?: number[] | null
  image_level_color_note: string
  duplicate_of_asset_ids: string[]
  metadata_warnings: string[]
  quality_warnings: string[]
  integrity_status: string
}

export interface DuplicateGroup {
  sha256: string
  asset_ids: string[]
  original_filenames: string[]
  note: string
}

export interface ReferenceAnalysisResult {
  match_id: string
  total_references: number
  readable_references: number
  invalid_or_missing_references: number
  counts_by_group: Record<string, number>
  counts_by_category: Record<string, number>
  counts_by_team: Record<string, number>
  duplicate_groups: DuplicateGroup[]
  items: ReferenceItemInspection[]
  findings: ValidationFinding[]
}

export interface SampledFrameInspection {
  frame_index: number
  timestamp_s?: number | null
  width: number
  height: number
  sharpness_laplacian_var: number
  mean_brightness: number
  exposure_warning?: string | null
  blur_warning?: string | null
  decode_status: string
  preview_relative_path?: string | null
}

export interface VideoAnalysisResult {
  match_id: string
  video_present: boolean
  file_exists: boolean
  readable: boolean
  original_filename?: string | null
  stored_filename?: string | null
  relative_path?: string | null
  container_format?: string | null
  codec_fourcc?: string | null
  file_size_bytes?: number | null
  sha256?: string | null
  fps?: number | null
  frame_count?: number | null
  duration_s?: number | null
  width?: number | null
  height?: number | null
  aspect_ratio?: number | null
  probing_status: string
  probing_error?: string | null
  decode_verified_count: number
  sampled_frame_count: number
  sampling_config: {
    max_sampled_frames: number
    sampling_strategy: string
    max_preview_width: number
    jpeg_quality: number
  }
  sampled_frames: SampledFrameInspection[]
  contact_sheet_relative_path?: string | null
  quality_warnings: string[]
  findings: ValidationFinding[]
}

export interface ConsistencyRelationship {
  relation_type: string
  subject_id?: string | null
  target_label?: string | null
  description: string
  provenance: string
}

export interface ConsistencyReport {
  match_id: string
  relationships: ConsistencyRelationship[]
  contradictions: ValidationFinding[]
  warnings: ValidationFinding[]
  provenance_note: string
}

export interface ReadinessAssessment {
  state: ReadinessState
  rule_id: string
  rule_explanation: string
  video_ready: boolean
  reference_ready: boolean
  context_completeness: string
  blocking_issues: ValidationFinding[]
  warnings: ValidationFinding[]
  missing_optional_information: string[]
  recommended_actions: string[]
  supporting_evidence: string[]
}

export interface InputAnalysisEvent {
  timestamp: string
  event_type: string
  status: string
  message: string
  details?: Record<string, any> | null
}

export interface InputAnalysisBundle {
  schema_version: string
  analyzer_version: string
  analysis_id: string
  job_id?: string | null
  match_id: string
  created_at: string
  source_video_sha256?: string | null
  source_video_relative_path?: string | null
  reference_checksums: Record<string, string | null>
  readiness: ReadinessAssessment
  contact_sheet_ref?: string | null
  warnings: string[]
  errors: string[]
  is_stale: boolean
  stale_reasons: string[]
  stale_marked_at?: string | null
  context_analysis?: ContextAnalysisResult
  reference_analysis?: ReferenceAnalysisResult
  video_analysis?: VideoAnalysisResult
  consistency_report?: ConsistencyReport
  events?: InputAnalysisEvent[]
}

export interface InputAnalysisRunSummary {
  analysis_id: string
  job_id?: string | null
  created_at: string
  analyzer_version: string
  readiness_state: ReadinessState
  is_stale: boolean
  stale_reasons: string[]
  warning_count: number
  error_count: number
}

export interface InputAnalysisJob extends ProcessingJob {
  events?: InputAnalysisEvent[]
}

export interface InputAnalysisOverviewResponse {
  match_id: string
  latest: InputAnalysisBundle | null
  runs: InputAnalysisRunSummary[]
  jobs: InputAnalysisJob[]
}

export interface OperatorKnowledge {
  schema_version: string
  match_id: string
  updated_at: string
  identification_conditions: string
  jersey_number_visibility?: string | null
  roster_available: boolean
  teams: Record<string, any>
  kit_references: Array<Record<string, any>>
  bib_references: Array<Record<string, any>>
  players: Array<Record<string, any>>
  jersey_numbers: Record<string, any>
  roster?: Array<Record<string, any>> | null
  operator_notes?: string | null
}

// ---------------------------------------------------------------------------
// Prompt 06: Roster, Identity Lifecycle, Audit History & Player Analytics
// ---------------------------------------------------------------------------

export interface TeamRecord {
  team_id: string
  match_id: string
  team_name: string
  side?: string | null
  kit_info?: string | null
  reference_asset_ids: string[]
  created_at: string
  updated_at: string
}

export interface PlayerRecord {
  player_id: string
  match_id: string
  team_id: string
  player_name: string
  jersey_number?: string | null
  position?: string | null
  reference_asset_ids: string[]
  notes?: string | null
  status: 'active' | 'archived'
  created_at: string
  updated_at: string
}

export interface JerseyConflict {
  team_id: string
  team_name: string
  jersey_number: string
  player_ids: string[]
  player_names: string[]
  severity: string
  message: string
}

export interface RosterManifest {
  match_id: string
  updated_at: string
  teams: TeamRecord[]
  players: PlayerRecord[]
  jersey_conflicts: JerseyConflict[]
}

export interface ReviewAuditEvent {
  review_id: string
  match_id: string
  job_id: string
  tracklet_id: string
  track_id: number
  action: string
  lifecycle_state: string
  previous_decision_id?: string | null
  previous_player_name?: string | null
  assigned_player_id?: string | null
  assigned_player_name?: string | null
  candidate_id?: string | null
  reviewer: string
  notes?: string | null
  timestamp: string
}

export interface PerPlayerAnalytics {
  player_id: string
  player_name: string
  jersey_number?: string | null
  team_id: string
  team_name: string
  roster_status: string
  associated_tracklets_count: number
  associated_tracklet_ids: string[]
  total_unique_observed_frames: number
  raw_sum_frames_before_dedup: number
  overlapping_tracklet_pairs: Array<{
    tracklet_a: string
    tracklet_b: string
    overlap_frames: number
  }>
  observed_player_duration_s?: number | null
  first_observed_frame: number
  last_observed_frame: number
  first_observed_time_s?: number | null
  last_observed_time_s?: number | null
  first_to_last_observation_span_frames: number
  first_to_last_observation_span_s?: number | null
  observed_intervals: Array<{
    start_frame: number
    end_frame: number
    frame_count: number
    start_s?: number | null
    end_s?: number | null
    observed_duration_s?: number | null
  }>
  tracklet_gaps: Array<{
    prev_frame: number
    next_frame: number
    missing_frames: number
    gap_duration_s?: number | null
  }>
  reference_features_available: boolean
  reference_features_count: number
  verification_status: string
  time_on_pitch_estimated: boolean
  terminology_note: string
}

export interface MatchPlayerAnalytics {
  match_id: string
  job_id: string
  generated_at: string
  fps_verified?: number | null
  fps_available: boolean
  summary: {
    total_tracklets: number
    verified_tracklets: number
    rejected_tracklets: number
    unknown_tracklets: number
    deferred_tracklets: number
    unreviewed_tracklets: number
    unresolved_tracklets: number
    review_completion_pct: number
    verified_players_count: number
    overall_embedding_coverage_pct: number
  }
  per_player: PerPlayerAnalytics[]
  team_coverage: Array<{
    team_id: string
    team_name: string
    side?: string | null
    verified_players_count: number
    unique_frames_with_verified_player: number
    observed_duration_s?: number | null
    frame_coverage_pct: number
  }>
  visibility_timeline: Array<{
    start_frame: number
    end_frame: number
    start_s?: number | null
    end_s?: number | null
    observed_tracklet_count: number
    verified_player_count: number
  }>
  metric_integrity: {
    time_on_pitch_supported: boolean
    ground_truth_accuracy_available: boolean
    unsupported_metrics: string[]
    note: string
  }
}

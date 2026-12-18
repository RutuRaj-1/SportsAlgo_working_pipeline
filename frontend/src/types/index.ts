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
  sha256?: string | null
  exists?: boolean
  valid_nonzero?: boolean
  integrity_match?: boolean
  recommended?: boolean
  status_label?: string | null
  selection_note?: string | null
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
    effective_vram_cap_gb?: number
    effective_vram_safety_margin_gb?: number
    profile_name?: string
    profile_label?: string
    vram_warning: boolean
    vram_warning_message?: string | null
  }
  configured_defaults: {
    detector_backend: string
    player_model_path: string
    player_model_exists: boolean
    tracker_backend: string
    reid_backend: string
    reid_model_path: string
    reid_model_exists: boolean
    reid_checkpoint_exists?: boolean
    active_for_web_jobs?: boolean
    note?: string
    img_size: number
    player_conf: number
    nms_iou_thresh: number
    nms_conf_thresh: number
  }
  effective_runtime?: {
    detector_backend?: string | null
    detector_model_path?: string | null
    detector_sha256?: string | null
    detector_selection_note?: string | null
    reid_backend?: string | null
    reid_model_path?: string | null
    reid_sha256?: string | null
    reid_backbone?: string | null
    reid_selection_note?: string | null
    hardware_profile_label?: string | null
    effective_vram_cap_gb?: number | null
    effective_vram_safety_margin_gb?: number | null
    detect_batch_size?: number | null
    reid_batch_size?: number | null
    reid_use_fp16?: boolean
    concurrent_tracker_passes?: boolean
    legacy_cli_40gb_cap_active_in_web?: boolean
  }
  pipeline_selections?: Array<{
    pipeline_id: string
    detector_model_path?: string | null
    detector_sha256?: string | null
    reid_backend?: string | null
    reid_model_path?: string | null
    reid_sha256?: string | null
    runtime_ready?: boolean
  }>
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

export interface AnnotatedVideoInfo {
  available: boolean
  job_id?: string | null
  filename: string
  relative_path?: string | null
  size_bytes: number
  codec: string
  stream_url?: string | null
  download_url?: string | null
  generated_at?: string | null
  source_video_sha256?: string | null
  reconciliation_run_id?: string | null
  identity_mapping_revision?: string | null
  current_reconciliation_run_id?: string | null
  current_identity_mapping_revision?: string | null
  verified_tracklets_count?: number
  verified_players_count?: number
  current_verified_tracklets_count?: number
  current_verified_players_count?: number
  is_outdated?: boolean
  outdated_reason?: string | null
}

export interface JobManifestResponse {
  match_id: string
  job_id: string
  job: ProcessingJob
  manifest?: Record<string, any> | null
  tracking_metrics?: Record<string, any> | null
  annotated_video?: AnnotatedVideoInfo | null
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
  idempotency_key?: string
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
    lifecycle_completed?: number
  }
  canonical_summary?: CanonicalMappingSummary | null
  runtime_checkpoints?: {
    detector_backend?: string | null
    detector_model_path?: string | null
    detector_sha256?: string | null
    reid_backend?: string | null
    reid_model_path?: string | null
    reid_sha256?: string | null
    tracker_backend?: string | null
    hardware_profile?: string | { profile_label?: string; vram_cap_gb?: number } | null
  } | null
  tracking_metrics?: Record<string, any> | null
  manifest?: Record<string, any> | null
  annotated_video?: AnnotatedVideoInfo | null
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
  /** Phase 8C (D18): false until team records are persisted (POST /roster/initialize or any roster write). */
  initialized?: boolean
  /** Phase 8C (D18): GET /roster never writes. */
  read_only?: boolean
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
  associated_original_track_ids?: number[]
  associated_tracklets?: CanonicalTrackletSegment[]
  observed_segment_gaps?: ObservedSegmentGap[]
  summary_line?: string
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
    eligible_tracklets?: number
    verified_tracklets: number
    verified_mapped_tracklets?: number
    unassigned_tracklets?: number
    pending_identity_review_tracklets?: number
    candidate_available_tracklets?: number
    rejected_tracklets: number
    unknown_tracklets: number
    deferred_tracklets: number
    reassigned_tracklets?: number
    unreviewed_tracklets: number
    unresolved_tracklets: number
    review_completion_pct: number
    verified_players_count: number
    unique_verified_canonical_players?: number
    verified_tracklet_coverage?: number
    verified_tracklet_coverage_pct?: number
    tracklets_per_canonical_player?: number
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

// ---------------------------------------------------------------------------
// Prompt 03–06: Evidence Sampling, Memory Diagnostics & Shadow Reconciliation
// ---------------------------------------------------------------------------

export type ReconciliationModeType = 'CAUSAL' | 'RETROSPECTIVE'

export type ReconciliationCandidateCategory =
  | 'PLAYER_REAPPEARANCE_CANDIDATE'
  | 'TRACKLET_REAPPEARANCE_CANDIDATE'
  | 'HUMAN_CONFIRMED_ASSOCIATION'
  | 'UNRESOLVED_IDENTITY'
  | 'REJECTED_ASSOCIATION'
  | 'INELIGIBLE_EVIDENCE'

export interface IdentityMemorySummary {
  initialized: boolean
  memory_scope_id?: string | null
  memory_health: 'UNINITIALIZED' | 'READY' | 'NEEDS_REBUILD' | 'STALE' | 'CORRUPT' | string
  staleness_status?: string
  memory_warnings?: string[]
  memory_revision?: string | null
  last_updated?: string | null
  short_term_window_seconds?: number
  short_term_entry_count?: number
  short_term_bytes?: number
  confirmed_player_count?: number
  confirmed_prototype_count?: number
  static_reference_count?: number
  quarantined_count?: number
  cannot_link_count?: number
  visibility_mask_status?: string[]
  statistics?: Record<string, any>
}

export interface EvidenceSampleRecord {
  sample_id: string
  tracklet_id: string
  frame_id: number
  timestamp_seconds?: number | null
  timestamp_source?: 'decoder_pts' | 'nominal_fps_estimate' | string | null
  bbox: [number, number, number, number]
  src_det_idx: number
  source_track_id: number
  crop_relative_path: string
  crop_sha256: string
  file_size_bytes: number
  crop_width: number
  crop_height: number
  stored_width: number
  stored_height: number
  detector_confidence: number
  bbox_height: number
  sharpness_measure: number
  embedding_valid: boolean
  visibility_mask_status: 'AVAILABLE' | 'ALL_ZERO_UNAVAILABLE' | 'INVALID_UNAVAILABLE' | string
  slot: string
  selection_reason: string
  url?: string | null
}

export interface TrackletEvidenceRecord {
  tracklet_id: string
  source_track_id: number
  evidence_status: 'READY' | 'NO_GENUINE_OBSERVATIONS' | 'NO_ELIGIBLE_OBSERVATIONS' | string
  crop_count: number
  samples: EvidenceSampleRecord[]
  rejected_observation_counts: Record<string, number>
}

export interface EvidenceSamplesResponse {
  match_id: string
  job_id: string
  initialized: boolean
  is_stale: boolean
  offset: number
  limit: number
  total: number
  tracklets: TrackletEvidenceRecord[]
}

export interface ContactSheetPageRecord {
  page_number: number
  relative_path: string
  sha256: string
  file_size_bytes: number
  tracklet_ids: string[]
  missing_sample_ids: string[]
  url?: string | null
}

export interface EvidenceContactSheetsResponse {
  match_id: string
  job_id: string
  initialized: boolean
  is_stale: boolean
  offset: number
  limit: number
  total: number
  pages: ContactSheetPageRecord[]
}

export interface ContextSnapshotRecord {
  frame_id: number
  timestamp_seconds: number
  timestamp_source: string
  capture_status: string
  relative_path?: string | null
  thumbnail_width?: number | null
  thumbnail_height?: number | null
  url?: string | null
}

export interface ContextSnapshotsResponse {
  match_id: string
  job_id: string
  initialized: boolean
  is_stale: boolean
  total: number
  snapshots: ContextSnapshotRecord[]
}

export interface ReconciliationRunRequest {
  reconciliation_mode: ReconciliationModeType
  as_of_timestamp?: number | null
  max_short_window_seconds?: number | null
  top_k?: number
  tracklet_id?: string | null
  force_rebuild?: boolean
}

export interface ReconciliationStatusResponse {
  initialized: boolean
  match_id: string
  job_id: string
  reconciliation_run_id?: string | null
  memory_initialized?: boolean
  memory_health?: string
  memory_scope_id?: string | null
  memory_revision?: string | null
  reconciliation_mode?: ReconciliationModeType | string | null
  as_of_timestamp?: number | null
  max_short_window_seconds?: number | null
  calibration_status: string
  shadow_mode: boolean
  candidate_count: number
  conflict_count: number
  excluded_candidate_count: number
  run_health: string
  staleness_status?: string
  last_updated?: string | null
  run_metrics?: {
    source_tracklets_inspected?: number
    eligible_source_tracklets?: number
    recent_tracklets_examined?: number
    persistent_player_profiles_examined?: number
    prototype_comparisons_attempted?: number
    prototype_comparisons_rejected?: number
    valid_candidates_generated?: number
    player_candidates_generated?: number
    tracklet_candidates_generated?: number
    conflict_exclusions?: number
    candidate_generation_seconds?: number
    persistence_seconds?: number
    persisted_bytes?: number
    outcome_counts?: Record<string, number>
  }
  warnings?: string[]
}

export interface PrototypeComparisonRecord {
  collection: 'CONFIRMED_TRACKLET' | 'STATIC_REFERENCE' | 'RECENT_TRACKLET' | string
  prototype_ref_id: string
  source_tracklet_id?: string | null
  frame_id?: number | null
  similarity: number
  comparison_mode: string
  visibility_mask_status?: string | null
  prototype_selection?: string | null
  suitability?: string | null
}

export interface ReconciliationCandidate {
  candidate_id: string
  reconciliation_run_id: string
  match_id: string
  source_job_id: string
  source_tracklet_id: string
  source_track_id: number
  candidate_type: 'PLAYER_REAPPEARANCE_CANDIDATE' | 'TRACKLET_REAPPEARANCE_CANDIDATE' | string
  decision_state: string
  target_player_id?: string | null
  target_player_name?: string | null
  target_team_id?: string | null
  target_team_name?: string | null
  target_tracklet_id?: string | null
  target_tracklet_source_id?: number | null
  target_tracklet_review_state?: string | null
  canonical_player_id?: string | null
  source_gallery_type: 'CONFIRMED_TRACKLET' | 'STATIC_REFERENCE' | 'HYBRID_CONFIRMED_AND_STATIC' | 'RECENT_ROLLING_MEMORY' | string
  temporal_gap_seconds?: number | null
  retrieved_after_short_window_expiry?: boolean
  appearance_similarity: number
  best_exemplar_similarity?: number | null
  median_pair_similarity?: number | null
  medoid_similarity?: number | null
  confirmed_prototype_similarity?: number | null
  static_reference_similarity?: number | null
  comparison_method: string
  comparison_modes: string[]
  valid_comparison_count: number
  valid_sample_count: number
  prototype_count: number
  confirmed_prototype_count: number
  static_reference_count: number
  evidence_quality_status: string
  visibility_mask_status: string
  used_unmasked_fallback: boolean
  model_provenance?: {
    backend?: string
    checkpoint_sha256?: string
    evidence_manifest_sha256?: string
  }
  evidence_sample_refs: Array<{
    sample_id: string
    frame_id: number
    src_det_idx: number
    crop_sha256: string
    timestamp_seconds?: number | null
  }>
  prototype_comparisons: PrototypeComparisonRecord[]
  conflict_flags: string[]
  cannot_link_blocked: boolean
  eligible: boolean
  ambiguity_flag: boolean
  calibration_status: string
  shadow_mode: boolean
  human_review_required: boolean
  reconciliation_mode: string
  review_status: string
  human_review_event_id?: string | null
  inclusion_reasons: string[]
  warnings: string[]
  canonical_resolution?: CandidateCanonicalResolution | null
  candidate_rank: number
  created_at: string
}

export interface CandidateCanonicalResolution {
  eligible_for_canonical_assignment: boolean
  resolution_status: string
  blocked_reasons: string[]
  required_action?: 'confirm' | 'manual_assign' | null
  resolved_player_id?: string | null
  resolved_player_name?: string | null
  resolved_jersey_number?: string | null
  resolved_team_id?: string | null
  resolved_team_name?: string | null
  anchor_tracklet_id?: string | null
  anchor_track_id?: number | null
  anchor_review_id?: string | null
  anchor_lifecycle_state?: string | null
  anchor_action?: string | null
  anchor_verified_at?: string | null
  overlapping_tracklets: Array<{
    tracklet_id: string
    track_id?: number | null
    overlap_frames: number
  }>
}

export interface ObservedSegmentGap {
  from_tracklet_id?: string | null
  from_track_id?: number | null
  to_tracklet_id?: string | null
  to_track_id?: number | null
  from_end_frame: number
  to_start_frame: number
  from_end_s?: number | null
  to_start_s?: number | null
  gap_frames: number
  gap_seconds?: number | null
  overlaps: boolean
  timestamp_source: string
  gap_label: 'OBSERVED_SEGMENT_GAP' | 'TEMPORAL_OVERLAP' | string
  note?: string
}

export interface CanonicalTrackletSegment {
  tracklet_id: string
  original_track_id: number
  first_frame: number
  last_frame: number
  first_timestamp_s?: number | null
  last_timestamp_s?: number | null
  first_observed_s?: number | null
  last_observed_s?: number | null
  observed_duration_s?: number | null
  genuine_observation_count: number
  unique_observed_frames: number
  appearance_status: string
  evidence_warnings: string[]
  lifecycle_state: string
  action?: string | null
  canonical_source?: string | null
  review_id?: string | null
  reviewer?: string | null
  timestamp?: string | null
  notes?: string | null
  crops?: TrackletCrop[]
}

export interface CanonicalPlayerCard {
  player_id: string
  player_name: string
  jersey_number?: string | null
  position?: string | null
  team_id: string
  team_name: string
  reference_asset_ids: string[]
  reference_photo_count: number
  eligible_reference_count: number
  reference_available: boolean
  identity_mapping_status: 'VERIFIED_MAPPED' | 'UNMAPPED' | string
  associated_tracklets_count: number
  associated_tracklet_ids: string[]
  associated_original_track_ids: number[]
  total_unique_observed_frames: number
  observed_player_duration_s?: number | null
  overlapping_tracklet_pairs: Array<Record<string, any>>
  associated_tracklets: CanonicalTrackletSegment[]
  observed_segment_gaps: ObservedSegmentGap[]
  summary_line: string
}

export interface CanonicalTeamSection {
  team_id: string
  team_name: string
  side?: string | null
  kit_info?: string | null
  players: CanonicalPlayerCard[]
}

export interface CanonicalMappingSummary {
  total_tracklets: number
  eligible_tracklets: number
  verified_mapped_tracklets: number
  unassigned_tracklets: number
  pending_identity_review_tracklets: number
  candidate_available_tracklets: number
  rejected_tracklets: number
  deferred_tracklets: number
  unknown_tracklets: number
  reassigned_tracklets: number
  unresolved_tracklets: number
  unique_verified_canonical_players: number
  active_roster_players?: number
  verified_tracklet_coverage: number
  verified_tracklet_coverage_pct: number
  tracklets_per_canonical_player: number
  multi_tracklet_players_count?: number
  reappearance_associations_count?: number
  reappearance_gaps_count?: number
  reappearance_15_20s_gaps_count?: number
  reconciliation_candidate_count?: number
}

export interface ReconciliationSummaryBrief {
  reconciliation_status: string
  reconciliation_run_id?: string | null
  reconciliation_mode?: string | null
  last_reconciliation_at?: string | null
  candidate_count: number
  player_candidate_count: number
  tracklet_candidate_count: number
  exclusion_count: number
}

export interface IdentityWorkspaceSummary {
  schema_version: string
  match_id: string
  job_id?: string | null
  source_video_sha256?: string | null
  canonical_state: string
  initialized: boolean
  evidence_available: boolean
  evidence_status: string
  total_stage9_tracklets: number
  total_canonical_players: number
  human_verified_canonical_identities: number
  verified_mapped_tracklets: number
  unassigned_tracklets: number
  candidate_associations_awaiting_review: number
  multi_tracklet_players_count: number
  reappearance_associations_count: number
  reappearance_gaps_count: number
  reappearance_15_20s_gaps_count: number
  rejected_associations_count: number
  memory_health: string
  memory_revision?: string | null
  reconciliation_status: string
  reconciliation_run_id?: string | null
  reconciliation_mode?: string | null
  last_reconciliation_at?: string | null
  last_updated?: string | null
}

export interface CanonicalPlayerDetailResponse {
  schema_version: string
  match_id: string
  job_id: string
  canonical_state: string
  player: CanonicalPlayerCard
  reappearances: ObservedSegmentGap[]
  review_history: ReviewAuditEvent[]
  reconciliation_summary?: ReconciliationSummaryBrief | null
  last_updated?: string | null
}

export interface CanonicalPlayerMappingResponse {
  schema_version: string
  match_id: string
  job_id?: string | null
  source_video_sha256?: string | null
  match_exists?: boolean
  job_exists?: boolean
  initialized: boolean
  canonical_state?:
    | 'STAGE_9_MISSING'
    | 'TRACKLET_INDEX_UNINITIALIZED'
    | 'EVIDENCE_UNAVAILABLE'
    | 'ROSTER_EMPTY'
    | 'NO_CANONICAL_ASSIGNMENTS'
    | 'READY'
    | string
  stage_9_available?: boolean
  tracklets_index_available?: boolean
  identity_manifest_available?: boolean
  evidence_available?: boolean
  evidence_status?: string
  evidence_stale?: boolean
  evidence_error?: string | null
  roster_empty?: boolean
  fps?: number | null
  last_updated?: string | null
  reconciliation_summary?: ReconciliationSummaryBrief | null
  teams: CanonicalTeamSection[]
  players: CanonicalPlayerCard[]
  jersey_conflicts: JerseyConflict[]
  summary: CanonicalMappingSummary
  identity_memory: IdentityMemorySummary
}

export interface ReconciliationExclusion {
  source_tracklet_id?: string | null
  target_type?: string | null
  target_id?: string | null
  exclusion_reason: string
  decision_state?: string | null
  suppressed_similarity?: number | null
  conflicts?: Array<Record<string, any>>
  temporal_check?: Record<string, any>
}

export interface ReconciliationCandidatesResponse extends ReconciliationStatusResponse {
  total: number
  limit: number
  offset: number
  candidates: ReconciliationCandidate[]
  exclusions: ReconciliationExclusion[]
}

export interface ReconciliationCandidateDetailResponse {
  match_id: string
  job_id: string
  reconciliation_run_id: string
  candidate: ReconciliationCandidate
  comparisons: Array<Record<string, any>>
  related_exclusions: ReconciliationExclusion[]
}

export interface ReconciliationRunResponse {
  ok: boolean
  idempotent_reuse: boolean
  manifest: Record<string, any>
  run_metrics: Record<string, any>
}

// ---------------------------------------------------------------------------
// Prompt 07: Ground-Truth Annotation & Quantitative Re-ID Evaluation Types
// ---------------------------------------------------------------------------

export type GroundTruthDatasetStatus = 'DRAFT' | 'FROZEN'
export type GroundTruthDatasetSplit = 'PILOT' | 'DEVELOPMENT' | 'HOLDOUT'
export type GroundTruthLabelStatus =
  | 'IDENTIFIED'
  | 'UNKNOWN'
  | 'AMBIGUOUS'
  | 'INSUFFICIENT_VISUAL_EVIDENCE'
  | 'CONTAMINATED_TRACKLET'
  | 'NOT_EVALUABLE'
export type GroundTruthAnnotationConfidence = 'HIGH' | 'MEDIUM' | 'LOW'
export type GroundTruthAdjudicationStatus =
  | 'SINGLE_ANNOTATOR'
  | 'AGREED'
  | 'DISAGREEMENT'
  | 'ADJUDICATED'

export interface GroundTruthCompletenessCounts {
  total_source_tracklets: number
  annotated_count: number
  unannotated_count: number
  identified_count: number
  unknown_count: number
  ambiguous_count: number
  insufficient_visual_evidence_count: number
  contaminated_tracklet_count: number
  not_evaluable_count: number
  distinct_gt_identities: number
  disagreement_count: number
  adjudicated_count: number
  agreed_count: number
  evaluable_count: number
  completeness_pct: number
}

export interface GroundTruthIdentity {
  schema_version: string
  gt_identity_key: string
  roster_player_id?: string | null
  roster_display_label?: string | null
  jersey_number?: string | null
  team_id?: string | null
  team_name?: string | null
  identity_verification_status: string
  supporting_reference_info?: string | null
  annotation_notes: string
  created_by: string
  created_at: string
  updated_at: string
}

export interface GroundTruthDatasetManifest {
  schema_version: string
  dataset_id: string
  dataset_family_id: string
  parent_dataset_id?: string | null
  match_id: string
  job_id: string
  source_video_sha256: string
  created_at: string
  updated_at: string
  annotator_id: string
  annotation_policy_version: string
  dataset_status: GroundTruthDatasetStatus
  dataset_revision: number
  evidence_revision: string
  evidence_available: boolean
  evidence_stale: boolean
  tracker_run_reference: string
  model_provenance: Record<string, any>
  embedding_space_reference: Record<string, any>
  fps: number
  frame_count: number
  duration_seconds: number
  dataset_split: GroundTruthDatasetSplit
  split_scope: string
  double_annotation_enabled: boolean
  annotation_completeness: GroundTruthCompletenessCounts
  frozen_at?: string | null
  notes: string
  integrity_status?: string
  integrity_error?: string
  blind_mode?: boolean
  predictions_withheld?: boolean
}

export interface GroundTruthTrackletQueueItem {
  tracklet_id: string
  source_track_id: number
  match_id: string
  job_id: string
  first_frame: number
  last_frame: number
  first_seen_timestamp: number
  last_seen_timestamp: number
  timestamp_source: string
  duration_seconds: number
  observation_count: number
  genuine_count: number
  synthetic_count: number
  evidence_status: string
  visibility_mask_status: string
  evidence_sample_count: number
  eligible_sample_count: number
  mean_crop_quality?: number | null
  preview_crop_url?: string | null
  annotation_status: string
  gt_identity_key?: string | null
  gt_identity_label?: string | null
  roster_player_id?: string | null
  annotation_confidence?: GroundTruthAnnotationConfidence | null
  adjudication_status?: GroundTruthAdjudicationStatus | null
  condition_tags: string[]
  annotation_revision: number
  annotated_at?: string | null
  annotator_id?: string | null
  annotation_note: string
}

export interface GroundTruthTrackletsResponse {
  dataset_id: string
  dataset_revision: number
  dataset_status: GroundTruthDatasetStatus
  dataset_split: GroundTruthDatasetSplit
  match_id: string
  job_id: string
  integrity_status: string
  blind_mode: boolean
  predictions_withheld: boolean
  evidence_available: boolean
  evidence_stale: boolean
  total: number
  limit: number
  offset: number
  tracklets: GroundTruthTrackletQueueItem[]
  completeness: GroundTruthCompletenessCounts
}

export interface GroundTruthTrackletDetailResponse {
  dataset_id: string
  dataset_revision: number
  dataset_status: GroundTruthDatasetStatus
  match_id: string
  job_id: string
  integrity_status: string
  blind_mode: boolean
  predictions_withheld: boolean
  tracklet: Record<string, any>
  annotation?: Record<string, any> | null
  annotation_history: Array<Record<string, any>>
  identities: GroundTruthIdentity[]
  static_reference_assets: Array<{
    asset_id: string
    category?: string | null
    team_side?: string | null
    player_id?: string | null
    filename?: string | null
    url: string
    source_label: string
  }>
}

export interface ReIDMetricSummary {
  metric_status: 'EVALUATED' | 'INSUFFICIENT_EVALUATION_DATA'
  evaluable_query_count: number
  queries_with_any_candidate: number
  queries_with_correct_top_1: number
  queries_with_correct_top_5: number
  queries_with_correct_any: number
  queries_with_wrong_top_1: number
  known_gt_candidates_total: number
  wrong_identity_candidates_total: number
  unresolved_target_candidates_total: number
  recall_at_1: number | null
  recall_at_5: number | null
  precision_at_1: number | null
  precision_at_5: number | null
  top_1_accuracy: number | null
  mrr: number | null
  candidate_coverage: number | null
  wrong_identity_candidate_rate: number | null
  mean_gap_seconds: number | null
  median_gap_seconds: number | null
}

export interface ReIDGapBucketRow {
  bucket_id: string
  label: string
  min_seconds_inclusive: number
  max_seconds_exclusive: number | null
  is_primary_target: boolean
  overall: ReIDMetricSummary
  tracklet_reappearance: ReIDMetricSummary
  player_reappearance: ReIDMetricSummary
}

export interface ReIDEvaluationManifest {
  schema_version: string
  evaluation_run_id: string
  match_id: string
  job_id: string
  dataset_id: string
  dataset_revision: number
  dataset_split: GroundTruthDatasetSplit
  split_scope: string
  reconciliation_run_id: string
  reconciliation_mode: string
  source_video_sha256: string
  model_provenance: Record<string, any>
  embedding_space_reference: Record<string, any>
  evaluation_status: 'EVALUATED' | 'INSUFFICIENT_GROUND_TRUTH'
  real_match_reid_accuracy_status: string
  frame_level_tracking_metrics_status: string
  calibration_status: string
  shadow_mode: boolean
  auto_confirm_enabled: boolean
  input_signature: string
  total_gt_tracklets: number
  total_identified_tracklets: number
  evaluable_query_count: number
  tracklet_reappearance_query_count: number
  player_reappearance_query_count: number
  integrity_status: string
  integrity_error?: string
  notes: string
  created_at: string
}

export interface ReIDEvaluationDetailResponse extends ReIDEvaluationManifest {
  metrics: {
    schema_version: string
    evaluation_status: 'EVALUATED' | 'INSUFFICIENT_GROUND_TRUTH'
    real_match_reid_accuracy_status: string
    frame_level_tracking_metrics: { status: string; reason: string }
    calibration_status: string
    shadow_mode: boolean
    auto_confirm_enabled: boolean
    reconciliation_mode: string
    evaluation_scope: string
    dataset_split: string
    overall: ReIDMetricSummary
    by_candidate_type: Record<string, ReIDMetricSummary>
    by_gap_bucket: ReIDGapBucketRow[]
    quality_strata: {
      by_visibility_mask_status: Record<string, ReIDMetricSummary>
      by_evidence_status: Record<string, ReIDMetricSummary>
      by_condition_tag: Record<string, ReIDMetricSummary>
    }
    exclusion_counts: Record<string, number>
    gt_dataset_completeness: GroundTruthCompletenessCounts
    warnings: string[]
  }
  exclusions_summary: {
    schema_version: string
    counts: Record<string, number>
    items: Array<Record<string, any>>
  }
  idempotent_reuse?: boolean
}

export interface ReIDEvaluationQueryRecord {
  tracklet_id: string
  source_track_id: number
  gt_identity_key: string
  roster_player_id?: string | null
  first_frame: number
  last_frame: number
  first_seen_timestamp: number
  last_seen_timestamp: number
  duration_seconds: number
  has_prior_gt_tracklet: boolean
  latest_prior_gt_tracklet_id?: string | null
  expected_gap_seconds?: number | null
  gap_bucket?: string | null
  evidence_status: string
  visibility_mask_status: string
  condition_tags: string[]
  reconciliation_mode: string
  reconciliation_outcome?: string | null
  reconciliation_exclusion_reasons: string[]
  candidate_count: number
  top_1_verdict: string
  evaluated_candidates: Array<{
    candidate_id: string
    candidate_rank?: number | null
    candidate_type: string
    source_gallery_type?: string | null
    target_player_id?: string | null
    target_player_name?: string | null
    target_tracklet_id?: string | null
    appearance_similarity?: number | null
    best_exemplar_similarity?: number | null
    temporal_gap_seconds?: number | null
    retrieved_after_short_window_expiry?: boolean
    ambiguity_flag?: boolean
    verdict: 'CORRECT' | 'WRONG_IDENTITY' | 'UNRESOLVED_TARGET'
    target_gt_identity_key?: string | null
    resolution_note?: string | null
  }>
}

export interface ReIDEvaluationQueriesResponse {
  evaluation_run_id: string
  match_id: string
  total: number
  limit: number
  offset: number
  queries: ReIDEvaluationQueryRecord[]
}

// ---------------------------------------------------------------------------
// Phase 6: canonical identity events (event-first) and canonical identity reads
// ---------------------------------------------------------------------------
export type CanonicalIdentityEventType =
  | 'link_tracklets'
  | 'cannot_link_tracklets'
  | 'assign_identity_to_roster'
  | 'merge_identities'
  | 'split_identity'
  | 'revoke'

export type CanonicalIdentityStateValue = 'UNKNOWN' | 'PROVISIONAL' | 'VERIFIED' | 'AMBIGUOUS'

export interface TrackletReferenceInput {
  tracklet_id?: string
  source_track_id?: number
  job_id?: string
}

export interface IdentityEventSubmitPayload {
  event_type: CanonicalIdentityEventType
  job_id: string
  idempotency_key: string
  reviewer: string
  subject?: TrackletReferenceInput
  object?: TrackletReferenceInput
  canonical_identity_id?: string
  other_canonical_identity_id?: string
  roster_player_id?: string
  departing_members?: TrackletReferenceInput[]
  revokes_event_id?: string
  acknowledge_conflict?: boolean
  expected_canonical_revision?: string
  candidate_id?: string
  reconciliation_run_id?: string
  notes?: string
}

export interface CanonicalTrackletMember {
  job_id: string
  tracklet_id: string
  source_track_id: number
}

export interface CanonicalIdentityConflict {
  type: string
  tracklets?: Array<{ job_id: string; tracklet_id: string }>
  roster_player_ids?: string[]
  conflicting_event_ids?: string[]
  supporting_event_ids?: string[]
  [key: string]: unknown
}

export interface CanonicalIdentitySummary {
  canonical_identity_id: string
  display_player_number: number
  state: CanonicalIdentityStateValue | 'RETIRED' | 'SUPERSEDED'
  trusted?: boolean
  roster_player_id?: string | null
  roster_player_name?: string | null
  display_label?: string
  member_count: number
  members: CanonicalTrackletMember[]
  source_job_ids?: string[]
  conflict_count?: number
  conflict_types?: string[]
  aliases?: Array<{ canonical_identity_id: string; display_player_number: number; superseded_by_event_id?: string }>
  allocating_event_id?: string
}

export interface CanonicalProjectionInfo {
  status: string
  source: 'PERSISTED' | 'EPHEMERAL' | string
  persisted_status: 'READY' | 'NOT_BUILT' | 'STALE' | 'CORRUPT' | string
  revision: string
  initialized: boolean
  last_event_id?: string | null
  event_count?: number
  history_status?: string
}

export interface CanonicalIdentityListResponse {
  match_id: string
  projection: CanonicalProjectionInfo
  state_filter: string[] | null
  total: number
  limit: number
  offset: number
  identities: CanonicalIdentitySummary[]
  unresolved_tracklets: number
}

export interface CanonicalIdentityDetailResponse {
  match_id: string
  requested_canonical_identity_id: string
  resolved_canonical_identity_id: string | null
  resolved_from_alias: boolean
  allocation_status: 'ACTIVE' | 'RETIRED' | 'SUPERSEDED'
  projection: CanonicalProjectionInfo
  identity: (CanonicalIdentitySummary & {
    member_details: Array<Record<string, unknown>>
    segment_gaps: Array<Record<string, unknown>>
    conflicts: CanonicalIdentityConflict[]
    warnings: Array<Record<string, unknown>>
    supporting_event_ids: string[]
  }) | null
  events?: Array<Record<string, unknown>>
}

export interface TrackletCanonicalResponse {
  match_id: string
  job_id: string
  tracklet_id: string
  source_track_id: number
  state: CanonicalIdentityStateValue
  canonical_identity_id: string | null
  display_player_number: number | null
  display_label: string
  identity: CanonicalIdentitySummary | null
  projection: CanonicalProjectionInfo
}

export interface IdentityEventResult {
  ok: boolean
  commit_status: 'COMMITTED' | 'ALREADY_COMMITTED'
  idempotent_replay: boolean
  event_id: string
  event_type: CanonicalIdentityEventType
  job_id: string
  affected_canonical_identity_ids: string[]
  canonical_revision: string | null
  memory_revision: string | null
  projection_status: 'CONSISTENT' | 'RECOVERY_REQUIRED'
  projection_recovery_required: boolean
  projection_errors: Array<{ projection: string; error: string }>
  new_conflicts: CanonicalIdentityConflict[]
  resulting_state: {
    canonical_revision?: string
    identities?: Array<CanonicalIdentitySummary & { conflicts: CanonicalIdentityConflict[] }>
    tracklets?: Array<CanonicalTrackletMember & { state: CanonicalIdentityStateValue; canonical_identity_id: string | null; display_player_number: number | null }>
  }
  /** Client-side classification of the HTTP outcome (added by submitIdentityEvent). */
  outcome: 'COMMITTED' | 'IDEMPOTENT_REPLAY' | 'COMMITTED_PROJECTION_RECOVERY_REQUIRED'
}

// ---------------------------------------------------------------------------
// Phase 8C: match overview, workflows, group-level review, timelines, evidence and video discovery
// (contract: SPORTSALGO_FRONTEND_API_REFERENCE.md). Machine proposals are never authoritative.
// ---------------------------------------------------------------------------
export type Freshness = { status: 'CURRENT' | 'STALE'; changed_dependencies: string[]; error?: string }

export interface WorkflowStageView {
  stage: string
  status?: string
  progress?: 'INDETERMINATE'
  child_progress_pct?: number | null
  [key: string]: unknown
}

export interface WorkflowStatusView {
  workflow_id: string
  match_id: string
  status: 'RUNNING' | 'COMPLETED' | 'FAILED' | 'CANCELLED' | 'RECOVERY_REQUIRED' | string
  stage: string
  processing_profile: string
  source_job_id: string | null
  outputs: { proposal_run_id?: string; render_id?: string; [key: string]: unknown } | null
  failure: { code: string; message?: string; retry_eligible?: boolean } | null
  review_readiness: Record<string, unknown> | null
  stages: WorkflowStageView[]
  completed_stages: string[]
  retry_eligible: boolean
  outputs_ready: boolean
  outputs_freshness: 'CURRENT' | 'STALE' | 'NOT_APPLICABLE'
  authoritative_events_created?: number
  created_at?: string
  updated_at?: string
}

export interface VideoOutputRow {
  render_id: string
  mode: 'RAW' | 'PROPOSED' | 'CANONICAL'
  created_at?: string
  publication_status?: string
  integrity_status: 'VERIFIED' | 'CORRUPT' | 'UNREADABLE'
  proposal_run_id?: string | null
  canonical_revision?: string | null
  render_config?: { scale: number; codec: string; include_audio: boolean }
  output?: { codec?: string; width?: number; height?: number; frame_count?: number; duration_seconds?: number; bytes?: number; sha256?: string; audio?: unknown; fps?: number }
  download_url: string
  provenance_url?: string
  freshness?: Freshness
  is_current: boolean
  output_role: 'CURRENT' | 'HISTORICAL'
  // Phase 9B (additive): render provenance used to decide whether two outputs can be synchronised.
  match_id?: string
  job_id?: string
  source_video_sha256?: string | null
  stage_9_sha256?: string | null
  renderer_version?: string | null
  media_timing?: { clock_status?: string | null; classification?: string | null; timing?: 'SOURCE_FRAME_RATE_PRESERVED' | 'NOMINAL_FPS_RETIMED' | string } | null
  render_metrics?: { render_seconds?: number | null; encode_seconds?: number | null; total_seconds?: number | null }
  error?: string
}

export interface VideoModeSummary {
  status: 'CURRENT' | 'STALE_ONLY' | 'NOT_RENDERED' | 'RENDERED'
  current_render_ids: string[]
  output_count: number
}

export interface SourceVideoInfo {
  available: boolean
  url?: string | null
  original_filename?: string
  sha256?: string
  fps?: number | null
  frame_count?: number | null
  duration_s?: number | null
  width?: number | null
  height?: number | null
  file_size_bytes?: number
  byte_range_requests?: boolean
  reason?: string | null
}

export interface JobVideoOutputs {
  job_id: string
  videos: VideoOutputRow[]
  modes: Record<'RAW' | 'PROPOSED' | 'CANONICAL', VideoModeSummary>
  freshness_checked: boolean
  legacy_annotated_overlay: { available: boolean; download_url?: string; note?: string }
  // Phase 9B (additive)
  media_clock?: { status: string; classification?: string | null; nominal_fps?: number | null; verified: boolean }
  source_video_sha256?: string | null
  stage_9_sha256?: string | null
}

export interface MatchVideosResponse {
  match_id: string
  source_video: SourceVideoInfo
  jobs: JobVideoOutputs[]
  note: string
}

export interface MatchOverview {
  schema_version: string
  match_id: string
  match: Record<string, unknown>
  source_video: SourceVideoInfo
  cv_jobs: Array<{ job_id: string; status: string; pipeline_id?: string; tracklets_available: boolean }>
  selected_job_id: string | null
  job_selection: 'REQUESTED' | 'LATEST_COMPLETED_CV_JOB' | 'NO_COMPLETED_CV_JOB'
  semantics: { machine_vs_canonical: string; scores: string; accuracy: string }
  workflow: (Partial<WorkflowStatusView> & { proposal_run_id?: string | null; render_id?: string | null }) | { status: 'NONE' }
  workflow_count: number
  canonical: {
    canonical_revision: string | null
    projection_source: 'PERSISTED' | 'EPHEMERAL' | null
    projection_status: string
    persisted_status?: string
    human_authorised_identity_count: number
    identities_by_state: Record<string, number>
    verified_roster_identity_count: number
    ambiguous_identities: Array<{ canonical_identity_id: string; display_player_number: number; conflict_types: string[] }>
    active_cannot_links: number
  }
  projection_consistency: { status: 'CONSISTENT' | 'RECOVERY_REQUIRED' | 'AUTHORITATIVE_LOG_RECOVERY_REQUIRED' | 'UNAVAILABLE'; lagging_projections?: string[]; recovery_route?: string }
  tracklets: {
    total: number
    evidence_eligible: number | null
    evidence_ineligible: number | null
    evidence_status_counts: Record<string, number>
    evidence_stale: boolean | null
    canonically_associated: number
    canonically_unresolved: number
    synthetic_flag_available: boolean
  } | null
  machine_proposals: {
    authoritative: false
    runs: Array<{ proposal_run_id: string; mode: string; profile?: string; created_at?: string; freshness?: string }>
    current_proposal_run_ids: string[]
    selected_proposal_run_id: string | null
    selected_run_freshness: string | null
    proposal_group_count: number | null
    groups_by_status: Record<string, number> | null
    review_required_group_count: number | null
    machine_associated_tracklets: number | null
    machine_unresolved_tracklets: number | null
    unresolved_by_reason: Record<string, number> | null
    suspicious_tracklet_counts: Record<string, number> | 'NOT_COMPUTED_FOR_RUN'
    note: string
  } | null
  review: {
    selected_proposal_run_id: string | null
    review_state_counts: Record<GroupReviewStateValue, number> | null
    pending_group_reviews: number | null
    batches: { total: number; by_status: Record<string, number>; needing_attention: string[] }
  } | null
  videos: { modes: JobVideoOutputs['modes']; freshness_checked: boolean; outputs: Partial<VideoOutputRow>[] } | { error: string } | null
  evaluation: { ground_truth_datasets: number; frozen_datasets: number; evaluation_runs: number; real_match_reid_accuracy: 'NOT_MEASURED' | string } | null
}

export type GroupReviewStateValue =
  | 'UNREVIEWED'
  | 'IN_REVIEW'
  | 'DEFERRED'
  | 'REJECTED'
  | 'ACCEPTED'
  | 'PARTIALLY_ACCEPTED'

export interface GroupReviewState {
  review_state: GroupReviewStateValue
  pending: boolean
  excluded_tracklet_ids: string[]
  rejected_relationship_ids: string[]
  deferred_relationship_ids: string[]
  different_person_event_ids: string[]
  disposition_count: number
  last_disposition_at: string | null
  batches: Array<{ batch_id: string; batch_status: GroupReviewBatchStatus; committed_event_ids: string[] }>
  canonical_membership: 'ALL_MEMBERS_IN_ONE_IDENTITY' | 'NONE' | 'PARTIAL_OR_SPLIT' | null
  authoritative: false
}

export interface GroupReviewQueue {
  match_id: string
  job_id: string
  proposal_run_id: string
  proposal_mode: 'UNASSISTED' | 'ASSISTED'
  freshness: Freshness
  journal_status: string
  review_state_counts: Partial<Record<GroupReviewStateValue, number>>
  pending_groups: number
  groups: Array<GroupReviewState & { proposal_group_id: string; proposal_label: string; kind: string; machine_status: 'PROPOSED' | 'REVIEW_REQUIRED'; member_count: number; tracklet_ids: string[] }>
  authoritative: false
}

export interface GroupReviewRequest {
  job_id: string
  proposal_run_id?: string
  proposal_group_id?: string
  selected_tracklet_ids?: string[]
  excluded_tracklet_ids?: string[]
  selected_relationship_ids?: string[]
  /** Explicit human links (tracklet id pairs); the only way to connect tracklets the proposal does not connect. */
  additional_links?: Array<[string, string]>
  canonical_identity_id?: string
  acknowledge_warnings?: boolean
}

export interface GroupReviewCommitRequest extends GroupReviewRequest {
  reviewer: string
  idempotency_key: string
  expected_canonical_revision: string
  expected_proposal_content_sha256?: string
  notes?: string
}

export type GroupReviewPlanStatus =
  | 'READY'
  | 'NOTHING_TO_COMMIT'
  | 'BLOCKED'
  | 'DISCONNECTED_SELECTION'
  | 'STALE_PROPOSAL'
  | 'ACKNOWLEDGEMENT_REQUIRED'
  | 'INVALID_SELECTION'

export interface ReviewPlanRelationship {
  relationship_id: string | null
  role: 'SUPPORTING' | 'COMPETING' | 'HUMAN_ESTABLISHED' | 'HUMAN_ADDED'
  earlier: string
  later: string
  appearance_similarity?: number | null
  margin?: number | null
  genuine_gap_seconds?: number | null
  decision?: string
  source: 'PROPOSAL' | 'HUMAN_ADDED'
  status?: 'WILL_LINK' | 'ALREADY_SATISFIED'
  reason?: string
}

export interface ReviewPlanOperation {
  index: number
  event_type: 'link_tracklets'
  subject_tracklet_id: string
  object_tracklet_id: string
  relationship_id: string | null
  relationship_source: 'PROPOSAL' | 'HUMAN_ADDED'
  existing_identities: string[]
  effect: 'LINKS_UNASSIGNED' | 'EXTENDS_IDENTITY' | 'MERGES_IDENTITIES'
  idempotency_key: string
  status: 'PLANNED' | 'PENDING' | 'SUBMITTING' | 'COMMITTED' | 'ALREADY_COMMITTED' | 'REFUSED'
  event_id?: string
  recovered_from_audit?: boolean
  refusal?: { code: string; message?: string; [key: string]: unknown }
}

export interface GroupReviewPlan {
  plan_id: string
  authoritative: false
  plan_status: GroupReviewPlanStatus
  committable: boolean
  source: {
    match_id: string
    job_id: string
    kind: 'PROPOSAL_GROUP' | 'MANUAL'
    proposal_run_id?: string
    proposal_group_id?: string
    proposal_label?: string
    proposal_mode?: string
    machine_status?: string
    proposal_content_sha256?: string
    proposal_freshness?: Freshness
  }
  canonical_revision: string
  selection: {
    selected_tracklets: Array<{ tracklet_id: string; source_track_id: number; canonical_identity_id: string | null; display_player_number: number | null; canonical_state: string; source: string }>
    excluded_tracklets: Array<{ tracklet_id: string; reason: string }>
    proposal_members: string[]
    persisted_exclusions: string[]
  }
  relationships: { selected: ReviewPlanRelationship[]; competing: ReviewPlanRelationship[]; not_selected: ReviewPlanRelationship[] }
  components: string[][]
  component_count: number
  existing_canonical_memberships: Array<Record<string, unknown>>
  operations: ReviewPlanOperation[]
  resulting_identity: {
    allocation: 'NEW_IDENTITY' | 'EXTENDS_EXISTING' | 'MERGES_EXISTING'
    canonical_identity_id: string | null
    display_player_number: number | null
    simulated_state: CanonicalIdentityStateValue | null
    simulated_member_tracklet_ids: string[] | null
    simulated_conflicts: CanonicalIdentityConflict[]
    simulated_warnings: Array<Record<string, unknown>>
    trusted_after_commit: boolean
  }
  validation: {
    constraints_checked: string[]
    status: GroupReviewPlanStatus
    blocking_conflicts: CanonicalIdentityConflict[]
    projection_issues: Array<Record<string, unknown>>
    new_warnings: Array<Record<string, unknown>>
    unacknowledged_warnings: Array<Record<string, unknown>>
  }
  unresolved_after_commit: { relationships: ReviewPlanRelationship[]; competing_relationships: ReviewPlanRelationship[]; excluded_tracklets: string[] }
  review_state: GroupReviewState | null
}

export type GroupReviewBatchStatus =
  | 'IN_PROGRESS'
  | 'COMMITTED'
  | 'ALREADY_COMMITTED'
  | 'PARTIALLY_COMMITTED'
  | 'RECOVERY_REQUIRED'
  | 'REFUSED'
  | 'STALE_REVIEW_PLAN'
  | 'NOTHING_TO_COMMIT'
  | 'INTERRUPTED_BEFORE_FIRST_COMMIT'
  | 'COMMITTED_PROJECTIONS_PENDING'

export interface GroupReviewBatchResult {
  /** HTTP status of the response (added by the client): 201, 200 or 409. */
  http_status: number
  ok: boolean
  batch_id: string | null
  batch_status: GroupReviewBatchStatus
  code?: string
  message?: string
  idempotent_replay?: boolean
  atomic?: false
  operations?: ReviewPlanOperation[]
  committed_event_ids: string[]
  pending_operation_count?: number
  refused_operation?: ReviewPlanOperation | null
  stop_reason?: { code: string; [key: string]: unknown } | null
  revalidations?: Array<{ ok: boolean; reason: string | null; canonical_revision?: string; checked_at?: string }>
  expected_canonical_revision?: string
  canonical_revision_after?: string | null
  projection_status?: 'CONSISTENT' | 'RECOVERY_REQUIRED' | null
  resulting_state?: IdentityEventResult['resulting_state']
  plan?: GroupReviewPlan
  affected?: {
    video_outputs?: Array<Pick<VideoOutputRow, 'render_id' | 'mode' | 'proposal_run_id' | 'freshness' | 'integrity_status' | 'created_at'>>
    proposal_runs?: Array<{ proposal_run_id: string; mode: string; freshness: Freshness }>
    render_hint?: { route: string; body: { mode: 'CANONICAL' }; note: string }
  }
}

export type GroupReviewDispositionAction =
  | 'EXCLUDE_MEMBER'
  | 'RESTORE_MEMBER'
  | 'REJECT_RELATIONSHIP'
  | 'DEFER_RELATIONSHIP'
  | 'RESTORE_RELATIONSHIP'
  | 'REJECT_PROPOSAL'
  | 'DEFER_PROPOSAL'
  | 'REOPEN_PROPOSAL'

export interface GroupReviewDispositionRequest {
  job_id: string
  proposal_run_id: string
  proposal_group_id: string
  action: GroupReviewDispositionAction
  tracklet_id?: string
  relationship_id?: string
  reviewer: string
  idempotency_key: string
  notes?: string
}

export interface GroupReviewDisposition {
  disposition_id: string
  match_id: string
  job_id: string
  proposal_run_id: string
  proposal_group_id: string
  proposal_label: string
  action: GroupReviewDispositionAction | 'DIFFERENT_PERSON_RECORDED'
  tracklet_id: string | null
  relationship_id: string | null
  linked_event_id: string | null
  reviewer: string
  notes: string | null
  recorded_at: string
  authoritative: false
}

export interface DifferentPersonRequest {
  job_id: string
  tracklet_a: string
  tracklet_b: string
  reviewer: string
  idempotency_key: string
  expected_canonical_revision?: string
  proposal_run_id?: string
  proposal_group_id?: string
  relationship_id?: string
  notes?: string
}

export interface GenuineInterval {
  start_frame: number
  end_frame: number
  frame_count: number
  start_seconds: number | null
  end_seconds: number | null
  duration_seconds: number | null
}

export interface PlaybackWindow {
  source_video_url: string
  start_seconds: number | null
  end_seconds: number | null
  seek_seconds: number | null
  clip_generation: string
}

export interface RepresentativeEvidence {
  evidence_status: 'READY' | 'NO_GENUINE_OBSERVATIONS' | 'NO_ELIGIBLE_OBSERVATIONS' | 'EVIDENCE_NOT_GENERATED' | string
  evidence_eligible?: boolean
  crop_count?: number
  samples: Array<{ sample_id: string; frame_id: number; timestamp_seconds: number; bbox: number[]; slot: string; url: string | null }>
  stale: boolean
  note?: string | null
}

export interface TrackletAppearance {
  job_id: string
  tracklet_id: string
  source_track_id: number
  observation_status: 'AVAILABLE' | 'GENUINE_FLAG_UNAVAILABLE' | 'NOT_IN_STAGE_9'
  full_extent: { first_frame: number; last_frame: number; first_seconds: number | null; last_seconds: number | null; row_count: number; synthetic_row_count: number }
  genuine_observation_count: number | null
  genuine_interval_count: number
  genuine_intervals: GenuineInterval[]
  intervals_truncated: boolean
  first_genuine_frame: number | null
  last_genuine_frame: number | null
  first_genuine_seconds: number | null
  last_genuine_seconds: number | null
  genuine_visible_seconds: number | null
  representative_evidence?: RepresentativeEvidence
  playback?: PlaybackWindow
}

export interface AppearanceGap {
  job_id: string
  from_tracklet_id: string
  to_tracklet_id: string
  from_last_genuine_seconds: number | null
  to_first_genuine_seconds: number | null
  genuine_gap_seconds: number | null
  /** TRACKLET_BOUNDARY = tracker hand-over; NOT_OBSERVED = not visible to the tracker (not a confirmed exit). */
  gap_kind: 'TRACKLET_BOUNDARY' | 'NOT_OBSERVED' | 'OVERLAP' | 'UNKNOWN'
}

export interface ObservationMetrics {
  definition: string
  tracklet_appearance_count: number
  reappearance_count: number
  tracklet_boundary_count: number
  longest_unobserved_gap_seconds: number | null
  genuine_observation_count: number
  genuine_visible_seconds: number | null
  first_genuine_seconds: number | null
  last_genuine_seconds: number | null
  per_job: Record<string, Record<string, unknown>>
  unsupported_metrics?: Record<string, string>
  coordinate_space: 'IMAGE_PIXELS'
}

export interface CanonicalIdentityTimeline {
  timeline_kind: 'CANONICAL_IDENTITY'
  authoritative: true
  match_id: string
  requested_canonical_identity_id: string
  resolved_canonical_identity_id: string | null
  alias_chain: string[]
  canonical_revision: string
  identity: {
    canonical_identity_id: string
    display_player_number: number
    state: CanonicalIdentityStateValue
    trusted: boolean
    roster_player_id: string | null
    roster_binding: { player_id: string; player_name: string; jersey_number: string | null; team_id: string } | null
    aliases: Array<Record<string, unknown>>
    history: Array<Record<string, unknown>>
    conflicts: CanonicalIdentityConflict[]
    warnings: Array<Record<string, unknown>>
    member_count: number
  } | null
  first_genuine_observation?: Record<string, unknown> | null
  last_genuine_observation?: Record<string, unknown> | null
  appearances?: Array<TrackletAppearance & { joined_by_event_id?: string; supporting_event_ids?: string[] }>
  gaps?: AppearanceGap[]
  disappearance_intervals?: AppearanceGap[]
  metrics?: ObservationMetrics
  supporting_events?: Array<{ event_id: string; event_type: string; reviewer: string; timestamp: string }>
  media_clock?: { status: string; verified: boolean; note: string | null } | null
  observations_url?: string
}

export interface ProposalGroupTimeline {
  timeline_kind: 'MACHINE_PROPOSAL'
  authoritative: false
  match_id: string
  job_id: string
  proposal_run_id: string
  proposal_group_id: string
  proposal_label: string
  proposal_mode: 'UNASSISTED' | 'ASSISTED'
  kind: string
  machine_status: 'PROPOSED' | 'REVIEW_REQUIRED'
  effective_status: 'PROPOSED' | 'REVIEW_REQUIRED' | 'STALE'
  freshness: Freshness
  extended_multicue: boolean
  review_flags: string[]
  reliability_dependencies: string[]
  members: Array<TrackletAppearance & { role: string; current_canonical_identity_id: string | null; current_canonical_state: string; quality: Record<string, unknown> | null; quality_source: string; review_issues?: Array<Record<string, unknown>> }>
  gaps: AppearanceGap[]
  human_linked_members: string[]
  proposed_extensions: string[]
  supporting_relationships: Array<Record<string, unknown> & { relationship_id: string; score_semantics: string }>
  competing_relationships: Array<Record<string, unknown> & { relationship_id: string }>
  review_state: GroupReviewState
  /** Phase 9A: the job media clock (seek times are only trustworthy when verified). */
  media_clock?: { status: string; verified: boolean; note: string | null }
  acceptance: { allowed: boolean; reason: string | null; plan_route: string }
}

export interface ObservationPage {
  coordinate_space: 'IMAGE_PIXELS'
  include_synthetic: boolean
  stride: number
  total: number
  limit: number
  offset: number
  observations: Array<{ job_id: string; tracklet_id: string; frame_id: number; seconds: number | null; bbox: number[]; center: number[]; bottom_center: number[]; confidence: number | null; is_synthetic: boolean | null }>
}

export interface TrackletEvidenceView extends TrackletAppearance {
  match_id: string
  evidence: RepresentativeEvidence
  canonical: { state: CanonicalIdentityStateValue | 'UNKNOWN'; canonical_identity_id: string | null; display_player_number: number | null; canonical_revision: string | null }
  media_clock: { status: string; verified: boolean; note: string | null }
  playback: PlaybackWindow
  quality: { source: string; note: string }
  candidate_comparison: { route: string; note: string }
  observations_url: string
}

export * from './phase9b'

// Phase 9B contracts: analytics, tracklet inspector, revision-pinned exports and run diagnostics.
// Mirrors src/identity/match_analytics.py (read-only routes). Field names are the backend's; nothing is invented.

export interface CountMetric {
  value: number | null
  definition: string
  numerator?: number | null
  denominator?: number | null
  status?: 'OK' | 'UNDEFINED_EMPTY_DENOMINATOR' | 'UNAVAILABLE'
}

export interface DistributionRows {
  rows: Array<{ key: string; count: number }>
  [extra: string]: unknown
}

export interface GapBucket {
  bucket_id: string
  label: string
  low_seconds: number
  high_seconds: number | null
  boundary: string
}

export interface GapSeries {
  counts: Record<string, number>
  count: number
  excluded_non_positive_or_missing: number
  definition: string
}

export interface LongGapRow {
  relationship_class: 'CANDIDATE_RELATIONSHIP' | 'MACHINE_SELECTED_LINK' | 'HUMAN_REVIEWED_IDENTITY_GAP'
  relationship_id: string | null
  canonical_identity_id?: string
  display_player_number?: number
  earlier_tracklet_id: string
  later_tracklet_id: string
  earlier_last_genuine_seconds: number | null
  later_first_genuine_seconds: number | null
  genuine_gap_seconds: number | null
  decision: string | null
  appearance_similarity: number | null
  reasons: string[]
}

export interface ExportProvenance {
  match_id: string
  job_id: string
  stage_9_sha256: string | null
  source_video_sha256: string | null
  canonical_revision: string | null
  audit_history_sha256: string
  dispositions_sha256: string
  proposal_run_id: string | null
  proposal_content_sha256: string | null
  proposal_run_freshness: string | null
  evidence_status_sha256: string
  evidence_stale: boolean
  source_fingerprint: string
  proposal_algorithm_version?: string | null
  proposal_profile?: string | null
  proposal_config_fingerprint?: string | null
  experimental_profile?: boolean
  media_clock?: { status: string; verified: boolean; note: string | null }
  recognition_evaluation?: string
  calibration?: string
}

export interface MatchAnalytics {
  schema_version: string
  match_id: string
  job_id: string
  proposal_run_id: string | null
  proposal_run: null | {
    proposal_run_id: string
    mode: string
    profile: string | null
    freshness: { status: string; changed_dependencies: string[] } | null
    authoritative: false
    experimental: boolean
  }
  canonical_revision: string | null
  canonical_projection_status: string
  media_clock: { status: string; verified: boolean; note: string | null }
  provenance: ExportProvenance
  counts: Record<
    | 'source_tracklets' | 'evidence_eligible' | 'evidence_ineligible' | 'proposal_groups' | 'tracklets_in_proposals'
    | 'machine_unresolved' | 'active_canonical_identities' | 'canonically_associated_tracklets'
    | 'canonically_unresolved_tracklets' | 'machine_coverage' | 'machine_coverage_of_eligible' | 'canonical_coverage'
    | 'pending_group_reviews' | 'open_conflicts' | 'active_cannot_links' | 'open_quality_issues',
    CountMetric
  >
  distributions: {
    resolution: DistributionRows & { total: number; definition: string }
    evidence_status: DistributionRows & { total: number; stale: boolean; problem: string | null }
    proposal_group_size: DistributionRows & { total_groups: number; overlapping_tracklets: string[] }
    canonical_membership: DistributionRows & { total_identities: number; identities_by_state: Record<string, number> }
    reappearance_gaps: {
      buckets: GapBucket[]
      gap_definition: string
      series: {
        candidate_relationships: GapSeries
        machine_selected_links: GapSeries
        human_reviewed_identity_gaps: GapSeries
        independently_evaluated: { status: string; definition: string }
      }
    }
    review_states: DistributionRows & { error: string | null; authoritative: false }
    dispositions: DistributionRows & { journal_status: string; authoritative: false; definition: string }
    review_batches: DistributionRows
    stage_durations: {
      rows: Array<{ key: string; seconds: number; source: string }>
      cv_total_seconds: number | null
      peak_vram_mb: number | null
      errors: string[]
      definition: string
    }
    unresolved_reasons: DistributionRows & { total: number | null; source: string | null; definition: string }
  }
  consolidation: {
    original_stage9_tracking_ids: number
    machine_proposal_groups: number | null
    tracklets_in_machine_groups: number | null
    potential_machine_consolidation: { value: number | null; status: string; formula: string; note: string }
    reviewed_consolidation: { value: number; formula: string; excluded_ambiguous_identities: number; scope: string }
    remaining_identity_units_after_review: number
    remaining_identity_units_note: string
    unresolved_tracklets: number
    independently_established_player_count: string
  }
  long_gap_relationships: { total: number; rows: LongGapRow[]; truncated: boolean; definition: string }
  unsupported_metrics: Record<string, string>
  recognition_accuracy: string
  limitations: string[]
}

export interface InspectorFinding {
  code: string
  source: string
  detail: unknown
}

export interface TrackletInspection {
  schema_version: string
  match_id: string
  job_id: string
  tracklet_id: string
  local_tracking: { source_track_id: number; source_stage: string; note: string }
  lineage: Record<string, unknown>
  timeline: Record<string, any>
  evidence: Record<string, any>
  proposal: {
    proposal_run_id: string | null
    freshness: { status: string; changed_dependencies: string[] } | null
    authoritative: false
    groups: Array<{ proposal_group_id: string; proposal_label: string; status: string; kind: string; member_count: number; role: string | null }>
    unresolved: null | { reason: string; evidence_eligible: boolean; relationship_decisions: string[] }
    relationships_total: number
    relationships: Array<Record<string, any>>
  }
  reconciliation_candidates_route: string
  canonical: {
    state: string
    canonical_identity_id: string | null
    display_player_number: number | null
    canonical_revision: string | null
    identity: null | {
      canonical_identity_id: string
      display_player_number: number
      state: string
      member_tracklet_ids: string[]
      member_count: number
      roster_binding: null | { player_id: string; player_name: string; jersey_number: string | null; team_id: string }
      conflicts: Array<Record<string, any>>
      warnings: unknown[]
    }
  }
  cannot_links: Array<{ event_id: string; tracklets: Array<{ job_id: string; tracklet_id: string }> }>
  review_events: Array<Record<string, any>>
  dispositions: Array<Record<string, any>>
  review_batches: Array<Record<string, any>>
  findings: InspectorFinding[]
  explanation_policy: string
  media_clock: { status: string; verified: boolean; note: string | null }
  playback: { source_video_url?: string; start_seconds?: number | null; end_seconds?: number | null; seek_seconds?: number | null }
}

export interface ExportCatalog {
  match_id: string
  export_schema_version: string
  datasets: Array<{ dataset: string; formats: Array<'json' | 'csv'>; description: string }>
  max_page_size: number
}

export interface ExportPage {
  export_schema_version: string
  dataset: string
  generated_at: string
  scope: {
    match_id: string
    job_id: string
    proposal_run_id: string | null
    canonical_revision: string | null
    record_selection: 'ALL_RECORDS' | 'SELECTED_PLAYERS' | 'SELECTED_TIME_INTERVAL' | 'CURRENT_FILTER'
    filters: Record<string, unknown>
    revision_kind: 'CURRENT' | 'STALE_PROPOSAL_RUN'
  }
  provenance: ExportProvenance
  limitations: string[]
  columns: string[]
  total: number
  limit: number
  offset: number
  records: Array<Record<string, unknown>>
  complete: boolean
  pinning: string
}

export interface RunDiagnostics {
  benchmark_schema_version: string
  generated_at: string
  match_id: string
  job_id: string
  proposal_run_id: string | null
  [section: string]: unknown
}

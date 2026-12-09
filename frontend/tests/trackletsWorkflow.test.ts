import assert from 'node:assert/strict'
import test from 'node:test'

import {
  computePagination,
  DEFAULT_TRACKLET_PAGE_SIZE,
  filterTrackletsLocally,
  LIFECYCLE_STATE_OPTIONS,
  resolveCanonicalMappingViewState,
  resolveWorkspaceTrackletViewState,
  REVIEW_ACTION_FILTER_OPTIONS,
} from '../src/lib/trackletState.ts'
import {
  ApiError,
  fetchCanonicalPlayerMapping,
  fetchJobLineage,
  fetchTracklets,
  generateJobAnnotatedVideo,
  generateMatchIdentity,
  submitIdentityReview,
} from '../src/services/api.ts'
import type { AnalysisSummary, CanonicalPlayerMappingResponse, Tracklet } from '../src/types/index.ts'

function makeTracklet(overrides: Partial<Tracklet> = {}): Tracklet {
  return {
    track_id: 1,
    tracklet_id: 'track_0001',
    start_frame: 10,
    end_frame: 90,
    duration_frames: 81,
    duration_seconds: 2.7,
    avg_confidence: 0.91,
    valid_embedding_count: 15,
    embedding_coverage_ratio: 0.75,
    embedding_quality: 'STRONG',
    embedding_status: 'strong',
    human_review_status: 'pending',
    lifecycle_state: 'UNREVIEWED',
    candidates: [],
    overlap_warnings: [],
    ...overrides,
  }
}

const SAMPLE_SUMMARY: AnalysisSummary = {
  match_id: 'match_1',
  job_id: 'job_dec',
  model_name: 'SportsAlgo Deep-EIoU',
  ground_truth_available: false,
  identity_initialized: false,
  lineage_available: true,
  total_frames: 9049,
  fps: 30,
  total_detections: 85857,
  total_tracks: 513,
  persistent_tracks: 513,
  avg_track_duration_seconds: 5.9,
  high_confidence_tracks: 480,
  short_tracklets: 37,
  stage_counts: { stage_9_final: 513 },
  reid_metrics: {},
  diagnostics: {},
  artifacts: {},
}

test('view state differentiates uninitialized identity from filtered-empty and API errors', () => {
  assert.equal(
    resolveWorkspaceTrackletViewState({
      loading: true,
      summary: null,
      initialized: false,
      filteredCount: 0,
    }),
    'loading'
  )

  assert.equal(
    resolveWorkspaceTrackletViewState({
      loading: false,
      trackletsError: 'Network timeout',
      summary: SAMPLE_SUMMARY,
      initialized: false,
      filteredCount: 0,
    }),
    'error'
  )

  assert.equal(
    resolveWorkspaceTrackletViewState({
      loading: false,
      summaryError: '500 Internal Server Error',
      summary: null,
      initialized: false,
      filteredCount: 0,
    }),
    'error'
  )

  assert.equal(
    resolveWorkspaceTrackletViewState({
      loading: false,
      summary: null,
      initialized: false,
      filteredCount: 0,
    }),
    'no_cv_analysis'
  )

  // Key regression check: Stage 9 has 513 tracks, identity index missing -> identity_uninitialized
  assert.equal(
    resolveWorkspaceTrackletViewState({
      loading: false,
      summary: SAMPLE_SUMMARY,
      initialized: false,
      filteredCount: 0,
    }),
    'identity_uninitialized'
  )

  assert.equal(
    resolveWorkspaceTrackletViewState({
      loading: false,
      summary: { ...SAMPLE_SUMMARY, identity_initialized: true },
      initialized: true,
      filteredCount: 0,
    }),
    'filtered_empty'
  )

  assert.equal(
    resolveWorkspaceTrackletViewState({
      loading: false,
      summary: { ...SAMPLE_SUMMARY, identity_initialized: true },
      initialized: true,
      filteredCount: 50,
    }),
    'ready'
  )
})

test('pagination computes 11 pages cleanly across 513 tracklets at 50 per page', () => {
  assert.equal(DEFAULT_TRACKLET_PAGE_SIZE, 50)

  const page1 = computePagination(513, 50, 0)
  assert.deepEqual(page1, {
    total: 513,
    limit: 50,
    offset: 0,
    currentPage: 1,
    totalPages: 11,
    startRecord: 1,
    endRecord: 50,
    hasPrev: false,
    hasNext: true,
    prevOffset: 0,
    nextOffset: 50,
    lastPageOffset: 500,
  })

  const page11 = computePagination(513, 50, 500)
  assert.deepEqual(page11, {
    total: 513,
    limit: 50,
    offset: 500,
    currentPage: 11,
    totalPages: 11,
    startRecord: 501,
    endRecord: 513,
    hasPrev: true,
    hasNext: false,
    prevOffset: 450,
    nextOffset: 500,
    lastPageOffset: 500,
  })

  const empty = computePagination(0, 50, 100)
  assert.equal(empty.totalPages, 1)
  assert.equal(empty.startRecord, 0)
  assert.equal(empty.endRecord, 0)
  assert.equal(empty.offset, 0)
})

test('local filtering supports all lifecycle states, review actions, and canonical aliases', () => {
  const dataset: Tracklet[] = [
    makeTracklet({ track_id: 1, lifecycle_state: 'UNREVIEWED', human_review_status: 'pending' }),
    makeTracklet({
      track_id: 2,
      tracklet_id: 'track_0002',
      lifecycle_state: 'CANDIDATE_AVAILABLE',
      human_review_status: 'pending',
      candidates: [{ candidate_id: 'c1', player_id: 'p9', name: 'Marcus Silva', similarity_score: 0.72, rank: 1 }],
    }),
    makeTracklet({
      track_id: 3,
      lifecycle_state: 'CONFIRMED',
      human_review_status: 'confirm',
      confirmed_player_name: 'Marcus Silva',
    }),
    makeTracklet({
      track_id: 4,
      lifecycle_state: 'MANUALLY_ASSIGNED',
      human_review_status: 'manual_assign',
      confirmed_player_name: 'Devon Reid',
    }),
    makeTracklet({
      track_id: 5,
      lifecycle_state: 'MANUALLY_ASSIGNED',
      human_review_status: 'reassign',
      confirmed_player_name: 'Leo K',
    }),
    makeTracklet({ track_id: 6, lifecycle_state: 'REJECTED', human_review_status: 'reject' }),
    makeTracklet({ track_id: 7, lifecycle_state: 'UNKNOWN', human_review_status: 'unresolved' }),
    makeTracklet({ track_id: 8, lifecycle_state: 'DEFERRED', human_review_status: 'defer' }),
  ]

  for (const opt of LIFECYCLE_STATE_OPTIONS.filter((o) => o.value !== 'all')) {
    const out = filterTrackletsLocally(dataset, { lifecycleFilter: opt.value })
    assert.ok(out.length >= 1, `Expected match for lifecycle state ${opt.value}`)
    assert.ok(out.every((t) => t.lifecycle_state === opt.value))
  }

  for (const opt of REVIEW_ACTION_FILTER_OPTIONS.filter((o) => o.value !== 'all')) {
    const out = filterTrackletsLocally(dataset, { reviewFilter: opt.value })
    assert.ok(out.length >= 1, `Expected match for review filter ${opt.value}`)
  }

  // Canonical alias equivalence between mark_unknown and unresolved
  assert.deepEqual(
    filterTrackletsLocally(dataset, { reviewFilter: 'mark_unknown' }).map((t) => t.track_id),
    [7]
  )
  assert.deepEqual(
    filterTrackletsLocally(dataset, { searchQuery: 'Devon' }).map((t) => t.track_id),
    [4]
  )
})

test('api client builds paginated tracklet queries, preserves full review payload, and queries lineage', async () => {
  const captured: Array<{ url: string; method: string; body?: any }> = []
  const originalFetch = globalThis.fetch

  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input)
    captured.push({
      url,
      method: init?.method || 'GET',
      body: init?.body ? JSON.parse(String(init.body)) : undefined,
    })
    return new Response(JSON.stringify({ ok: true, tracklets: [], total: 0, initialized: false }), {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
    })
  }) as typeof fetch

  try {
    await fetchTracklets('m_dec', {
      lifecycle_state: 'CANDIDATE_AVAILABLE',
      review_status: 'pending',
      limit: 50,
      offset: 500,
    })
    assert.equal(
      captured[0].url,
      '/api/matches/m_dec/tracklets?lifecycle_state=CANDIDATE_AVAILABLE&review_status=pending&limit=50&offset=500'
    )

    await submitIdentityReview('m_dec', {
      track_id: 513,
      job_id: 'job_dec',
      action: 'reassign',
      assigned_player_id: 'plr_9',
      candidate_id: 'cand_9',
      notes: 'Jersey #9 visible at turn',
      reviewer: 'Coach',
      acknowledge_overlap: true,
    })
    assert.equal(captured[1].url, '/api/matches/m_dec/reviews')
    assert.equal(captured[1].method, 'POST')
    assert.deepEqual(captured[1].body, {
      track_id: 513,
      job_id: 'job_dec',
      action: 'reassign',
      assigned_player_id: 'plr_9',
      candidate_id: 'cand_9',
      confidence: 1,
      notes: 'Jersey #9 visible at turn',
      reviewer: 'Coach',
      acknowledge_overlap: true,
    })

    await generateMatchIdentity('m_dec', { job_id: 'job_dec', extract_crops: true })
    assert.equal(captured[2].url, '/api/matches/m_dec/identity/generate')
    assert.deepEqual(captured[2].body, { job_id: 'job_dec', extract_crops: true })

    await fetchJobLineage('m_dec', 'job_dec')
    assert.equal(captured[3].url, '/api/matches/m_dec/jobs/job_dec/lineage')

    await generateJobAnnotatedVideo('m_dec', 'job_dec', { force: true })
    assert.equal(captured[4].url, '/api/matches/m_dec/jobs/job_dec/annotated-video')
    assert.equal(captured[4].method, 'POST')
    assert.deepEqual(captured[4].body, { force: true })

    await fetchCanonicalPlayerMapping('m_dec', 'job_dec')
    assert.equal(captured[5].url, '/api/matches/m_dec/canonical-players?job_id=job_dec')
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('resolveCanonicalMappingViewState separates missing match/job, API 404/failure, uninitialized index, missing evidence, empty roster, empty assignments, and ready states', () => {
  const baseMapping: CanonicalPlayerMappingResponse = {
    schema_version: '1.0.0',
    match_id: 'match_88443e23',
    job_id: 'job_66c2fc24',
    match_exists: true,
    job_exists: true,
    initialized: true,
    canonical_state: 'EVIDENCE_UNAVAILABLE',
    stage_9_available: true,
    tracklets_index_available: true,
    evidence_available: false,
    evidence_status: 'NOT_INITIALIZED',
    roster_empty: true,
    fps: 30,
    teams: [],
    players: [],
    jersey_conflicts: [],
    summary: {
      total_tracklets: 513,
      verified_mapped_tracklets: 0,
      candidate_available_tracklets: 0,
      unassigned_tracklets: 513,
      pending_identity_review_tracklets: 513,
      rejected_tracklets: 0,
      deferred_tracklets: 0,
      unknown_tracklets: 0,
      reassigned_tracklets: 0,
      unresolved_tracklets: 0,
      unique_verified_canonical_players: 0,
      active_roster_players: 0,
      verified_tracklet_coverage: 0,
      verified_tracklet_coverage_pct: 0,
      tracklets_per_canonical_player: 0,
    },
    identity_memory: {
      schema_version: '1.0.0',
      match_id: 'match_88443e23',
      memory_revision: 0,
      memory_health: 'UNINITIALIZED',
      short_term_window_seconds: 30,
      short_term_tracklet_count: 0,
      confirmed_player_count: 0,
      confirmed_tracklet_prototype_count: 0,
      static_reference_player_count: 0,
      quarantine_tracklet_count: 0,
      cannot_link_count: 0,
      stale_reasons: [],
      feature_space: { input_height: 384, input_width: 128 },
    },
  }

  // 1. Stale backend route returning 404 on /canonical-players while /tracklets loaded -> API_FAILURE (not masked as empty)
  assert.equal(
    resolveCanonicalMappingViewState({
      mapping: null,
      mappingError: {
        endpoint: '/api/matches/match_88443e23/canonical-players?job_id=job_66c2fc24',
        url: 'http://127.0.0.1:5173/api/matches/match_88443e23/canonical-players?job_id=job_66c2fc24',
        status: 404,
        detail: 'Not Found',
      },
      trackletsError: null,
      trackletsInitialized: true,
    }),
    'API_FAILURE'
  )

  // 2. Real missing match or job returning 404 on both or explicit match/job detail -> MATCH_OR_JOB_NOT_FOUND
  assert.equal(
    resolveCanonicalMappingViewState({
      mapping: null,
      mappingError: {
        endpoint: '/api/matches/missing/canonical-players?job_id=missing_job',
        status: 404,
        detail: 'Job missing_job not found for match missing',
      },
      trackletsError: null,
    }),
    'MATCH_OR_JOB_NOT_FOUND'
  )

  // 3. Uninitialized tracklets index -> TRACKLET_INDEX_UNINITIALIZED
  assert.equal(
    resolveCanonicalMappingViewState({
      mapping: { ...baseMapping, initialized: false, canonical_state: 'TRACKLET_INDEX_UNINITIALIZED', tracklets_index_available: false },
    }),
    'TRACKLET_INDEX_UNINITIALIZED'
  )

  // 4. Tracklet index initialized (513 tracklets), evidence manifest absent -> EVIDENCE_UNAVAILABLE
  assert.equal(
    resolveCanonicalMappingViewState({
      mapping: baseMapping,
    }),
    'EVIDENCE_UNAVAILABLE'
  )

  // 5. Evidence initialized, roster empty -> ROSTER_EMPTY
  assert.equal(
    resolveCanonicalMappingViewState({
      mapping: {
        ...baseMapping,
        canonical_state: 'ROSTER_EMPTY',
        evidence_available: true,
        evidence_status: 'READY',
        roster_empty: true,
      },
      rosterPlayerCount: 0,
    }),
    'ROSTER_EMPTY'
  )

  // 6. Evidence + roster ready, zero verified canonical assignments -> NO_CANONICAL_ASSIGNMENTS
  assert.equal(
    resolveCanonicalMappingViewState({
      mapping: {
        ...baseMapping,
        canonical_state: 'NO_CANONICAL_ASSIGNMENTS',
        evidence_available: true,
        evidence_status: 'READY',
        roster_empty: false,
        summary: { ...baseMapping.summary, active_roster_players: 11 },
      },
      rosterPlayerCount: 11,
    }),
    'NO_CANONICAL_ASSIGNMENTS'
  )

  // 7. Verified canonical assignments exist -> READY
  assert.equal(
    resolveCanonicalMappingViewState({
      mapping: {
        ...baseMapping,
        canonical_state: 'READY',
        evidence_available: true,
        evidence_status: 'READY',
        roster_empty: false,
        summary: { ...baseMapping.summary, active_roster_players: 11, verified_mapped_tracklets: 3 },
      },
      rosterPlayerCount: 11,
    }),
    'READY'
  )
})

test('ApiError captures status, url, endpoint, and backend detail instead of masking 404/409 as empty', async () => {
  const originalFetch = globalThis.fetch
  globalThis.fetch = (async () =>
    new Response(JSON.stringify({ detail: 'Roster is empty' }), {
      status: 409,
      headers: { 'Content-Type': 'application/json' },
    })) as typeof fetch

  try {
    await assert.rejects(
      () => fetchCanonicalPlayerMapping('match_88443e23', 'job_66c2fc24'),
      (err: any) =>
        err instanceof ApiError &&
        err.status === 409 &&
        err.detail === 'Roster is empty' &&
        err.url === '/api/matches/match_88443e23/canonical-players?job_id=job_66c2fc24'
    )
  } finally {
    globalThis.fetch = originalFetch
  }
})

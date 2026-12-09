import assert from 'node:assert/strict'
import test from 'node:test'

import {
  buildEvidenceComparisonView,
  describeConflictCode,
  findClosestContextSnapshot,
  formatCandidateTypeLabel,
  formatGalleryTypeLabel,
  getSupportedActionsForCandidate,
  resolveMemoryHealthUi,
  resolveReconciliationViewState,
} from '../src/lib/reconciliationState.ts'
import {
  ApiError,
  fetchCanonicalPlayerMapping,
  fetchContextSnapshots,
  fetchEvidenceContactSheets,
  fetchEvidenceSamples,
  fetchIdentityMemorySummary,
  fetchReconciliationCandidateDetail,
  fetchReconciliationCandidates,
  fetchReconciliationStatus,
  fetchTracklets,
  runJobReconciliation,
  submitIdentityReview,
} from '../src/services/api.ts'
import type {
  ContextSnapshotRecord,
  IdentityMemorySummary,
  ReconciliationCandidate,
  ReconciliationCandidateDetailResponse,
  ReconciliationStatusResponse,
  TrackletEvidenceRecord,
} from '../src/types/index.ts'

function makeCandidate(overrides: Partial<ReconciliationCandidate> = {}): ReconciliationCandidate {
  return {
    candidate_id: 'rc_123456_trk_0005_plr_10',
    reconciliation_run_id: 'recon_abcdef123456',
    match_id: 'match_1',
    source_job_id: 'job_1',
    source_tracklet_id: 'trk_0005',
    source_track_id: 5,
    candidate_type: 'PLAYER_REAPPEARANCE_CANDIDATE',
    decision_state: 'PLAYER_REAPPEARANCE_CANDIDATE',
    target_player_id: 'plr_10',
    target_player_name: 'Marcus #10',
    target_team_id: 'team_a',
    target_team_name: 'Alpha FC',
    target_tracklet_id: null,
    canonical_player_id: null,
    source_gallery_type: 'HYBRID_CONFIRMED_AND_STATIC',
    temporal_gap_seconds: 65.0,
    retrieved_after_short_window_expiry: true,
    appearance_similarity: 0.9123,
    best_exemplar_similarity: 0.9345,
    median_pair_similarity: 0.9001,
    medoid_similarity: 0.915,
    confirmed_prototype_similarity: 0.9345,
    static_reference_similarity: 0.87,
    comparison_method: 'median_over_query_samples_of_max_prototype_cosine',
    comparison_modes: ['unmasked'],
    valid_comparison_count: 6,
    valid_sample_count: 2,
    prototype_count: 3,
    confirmed_prototype_count: 2,
    static_reference_count: 1,
    evidence_quality_status: 'READY',
    visibility_mask_status: 'ALL_ZERO_UNAVAILABLE',
    used_unmasked_fallback: true,
    model_provenance: {
      backend: 'bpbreid_swin6_candidate',
      checkpoint_sha256: 'c'.repeat(64),
      evidence_manifest_sha256: 'e'.repeat(64),
    },
    evidence_sample_refs: [
      {
        sample_id: 'trk_0005_early_2100',
        frame_id: 2100,
        src_det_idx: 500,
        crop_sha256: 'd'.repeat(64),
        timestamp_seconds: 70.0,
      },
    ],
    prototype_comparisons: [
      {
        collection: 'CONFIRMED_TRACKLET',
        prototype_ref_id: 'trk_0001_early_0',
        source_tracklet_id: 'trk_0001',
        frame_id: 0,
        similarity: 0.9345,
        comparison_mode: 'unmasked',
        visibility_mask_status: 'ALL_ZERO_UNAVAILABLE',
        prototype_selection: 'PROTECTED_MEDOID',
      },
      {
        collection: 'STATIC_REFERENCE',
        prototype_ref_id: 'asset_ref_99',
        source_tracklet_id: null,
        frame_id: null,
        similarity: 0.87,
        comparison_mode: 'unmasked',
        visibility_mask_status: 'ALL_ZERO_UNAVAILABLE',
        suitability: 'suitable_full_body',
      },
    ],
    conflict_flags: [],
    cannot_link_blocked: false,
    eligible: true,
    ambiguity_flag: false,
    calibration_status: 'NOT_CALIBRATED',
    shadow_mode: true,
    human_review_required: true,
    reconciliation_mode: 'CAUSAL',
    review_status: 'UNREVIEWED',
    human_review_event_id: null,
    inclusion_reasons: ['Persistent gallery match after rolling cache expiry.'],
    warnings: ['ALL_ZERO_UNAVAILABLE'],
    candidate_rank: 1,
    created_at: '2026-12-09T10:00:00Z',
    ...overrides,
  }
}

const READY_MEM: IdentityMemorySummary = {
  initialized: true,
  memory_scope_id: 'scope_1',
  memory_health: 'READY',
  staleness_status: 'CURRENT',
  memory_revision: 'rev_123456',
  short_term_window_seconds: 30,
  short_term_entry_count: 4,
  confirmed_player_count: 2,
  confirmed_prototype_count: 3,
  static_reference_count: 1,
  quarantined_count: 1,
  cannot_link_count: 1,
}

const INIT_STATUS: ReconciliationStatusResponse = {
  initialized: true,
  match_id: 'match_1',
  job_id: 'job_1',
  reconciliation_run_id: 'recon_abcdef123456',
  memory_initialized: true,
  memory_health: 'READY',
  memory_revision: 'rev_123456',
  reconciliation_mode: 'CAUSAL',
  calibration_status: 'NOT_CALIBRATED',
  shadow_mode: true,
  candidate_count: 2,
  conflict_count: 0,
  excluded_candidate_count: 1,
  run_health: 'HEALTHY',
  staleness_status: 'CURRENT',
}

test('memory health UI and reconciliation view states cover uninitialized, stale, corrupt, empty, and error states cleanly', () => {
  assert.equal(resolveMemoryHealthUi(null).health, 'UNINITIALIZED')
  assert.equal(resolveMemoryHealthUi(READY_MEM).tone, 'success')
  assert.equal(resolveMemoryHealthUi({ ...READY_MEM, memory_health: 'STALE' }).tone, 'warning')
  assert.equal(resolveMemoryHealthUi({ ...READY_MEM, memory_health: 'CORRUPT' }).tone, 'danger')

  assert.equal(
    resolveReconciliationViewState({
      loading: false,
      error: '500 Server Error',
      hasJob: true,
      memorySummary: READY_MEM,
      status: INIT_STATUS,
      candidateCount: 2,
    }),
    'error'
  )

  assert.equal(
    resolveReconciliationViewState({
      loading: false,
      hasJob: true,
      memorySummary: { initialized: false, memory_health: 'UNINITIALIZED' },
      status: { ...INIT_STATUS, initialized: false, run_health: 'UNINITIALIZED', candidate_count: 0 },
      candidateCount: 0,
    }),
    'memory_uninitialized'
  )

  assert.equal(
    resolveReconciliationViewState({
      loading: false,
      hasJob: true,
      memorySummary: READY_MEM,
      status: { ...INIT_STATUS, initialized: false, run_health: 'UNINITIALIZED', candidate_count: 0 },
      candidateCount: 0,
    }),
    'reconciliation_uninitialized'
  )

  assert.equal(
    resolveReconciliationViewState({
      loading: false,
      hasJob: true,
      memorySummary: READY_MEM,
      status: { ...INIT_STATUS, run_health: 'CORRUPT' },
      candidateCount: 0,
    }),
    'corrupt'
  )

  assert.equal(
    resolveReconciliationViewState({
      loading: false,
      hasJob: true,
      memorySummary: READY_MEM,
      status: INIT_STATUS,
      candidateCount: 0,
    }),
    'empty'
  )

  assert.equal(
    resolveReconciliationViewState({
      loading: false,
      hasJob: true,
      memorySummary: READY_MEM,
      status: INIT_STATUS,
      candidateCount: 2,
    }),
    'ready'
  )
})

test('supported human review actions prevent invalid canonical confirmation on tracklet-only candidates and blocked cannot-link pairs', () => {
  const playerCand = makeCandidate()
  const capsPlayer = getSupportedActionsForCandidate(playerCand, false)
  assert.equal(capsPlayer.canConfirm, true)
  assert.equal(capsPlayer.canReject, true)
  assert.equal(capsPlayer.canManualAssign, true)
  assert.equal(capsPlayer.canReassign, false)

  // Tracklet-to-tracklet candidate has no verified player ID -> confirm MUST be disallowed cleanly
  const trkCand = makeCandidate({
    candidate_id: 'rc_123456_trk_0002_trk_0001',
    candidate_type: 'TRACKLET_REAPPEARANCE_CANDIDATE',
    target_player_id: null,
    target_player_name: null,
    target_tracklet_id: 'trk_0001',
    source_gallery_type: 'RECENT_ROLLING_MEMORY',
    temporal_gap_seconds: 15.0,
  })
  const capsTrk = getSupportedActionsForCandidate(trkCand, false)
  assert.equal(capsTrk.canConfirm, false)
  assert.ok(capsTrk.confirmDisabledReason && capsTrk.confirmDisabledReason.includes('no verified roster player ID'))
  assert.equal(capsTrk.canReject, true)
  assert.equal(capsTrk.canManualAssign, true)

  // Previously cannot-link blocked candidate disables confirm while retaining reject/manual/reassign
  const blockedCaps = getSupportedActionsForCandidate(makeCandidate({ cannot_link_blocked: true }), false)
  assert.equal(blockedCaps.canConfirm, false)

  // Already confirmed tracklet switches cleanly to reassign mode
  const assignedCaps = getSupportedActionsForCandidate(playerCand, true)
  assert.equal(assignedCaps.canConfirm, false)
  assert.equal(assignedCaps.canManualAssign, false)
  assert.equal(assignedCaps.canReassign, true)
})

test('evidence comparison view links query crops, candidate prototypes, static refs, and nearest context snapshot without raw embeddings', () => {
  const cand = makeCandidate()
  const detail: ReconciliationCandidateDetailResponse = {
    match_id: 'match_1',
    job_id: 'job_1',
    reconciliation_run_id: 'recon_abcdef123456',
    candidate: cand,
    comparisons: [],
    related_exclusions: [{ exclusion_reason: 'CANNOT_LINK_REJECTED', target_id: 'plr_99' }],
  }

  const queryTrackEv: TrackletEvidenceRecord = {
    tracklet_id: 'trk_0005',
    source_track_id: 5,
    evidence_status: 'READY',
    crop_count: 1,
    rejected_observation_counts: {},
    samples: [
      {
        sample_id: 'trk_0005_early_2100',
        tracklet_id: 'trk_0005',
        frame_id: 2100,
        timestamp_seconds: 70.0,
        timestamp_source: 'decoder_pts',
        bbox: [10, 10, 70, 130],
        src_det_idx: 500,
        source_track_id: 5,
        crop_relative_path: 'tracklets/trk_0005/crops/ddd/early.jpg',
        crop_sha256: 'd'.repeat(64),
        file_size_bytes: 2048,
        crop_width: 60,
        crop_height: 120,
        stored_width: 80,
        stored_height: 160,
        detector_confidence: 0.92,
        bbox_height: 120,
        sharpness_measure: 185,
        embedding_valid: true,
        visibility_mask_status: 'ALL_ZERO_UNAVAILABLE',
        slot: 'early',
        selection_reason: 'TEMPORAL_REGION',
        url: '/api/matches/match_1/jobs/job_1/identity/crop/tracklets/trk_0005/crops/ddd/early.jpg',
      },
    ],
  }

  const targetTrackEv: TrackletEvidenceRecord = {
    tracklet_id: 'trk_0001',
    source_track_id: 1,
    evidence_status: 'READY',
    crop_count: 1,
    rejected_observation_counts: {},
    samples: [
      {
        ...queryTrackEv.samples[0],
        sample_id: 'trk_0001_early_0',
        tracklet_id: 'trk_0001',
        frame_id: 0,
        timestamp_seconds: 0.0,
        source_track_id: 1,
        url: '/api/matches/match_1/jobs/job_1/identity/crop/tracklets/trk_0001/crops/aaa/early.jpg',
      },
    ],
  }

  const { queryItems, candidateItems } = buildEvidenceComparisonView({
    detail,
    queryTrackEvidence: queryTrackEv,
    targetTrackEvidence: targetTrackEv,
  })

  assert.equal(queryItems.length, 1)
  assert.match(queryItems[0].imageUrl || '', /\/identity\/crop\/tracklets\/trk_0005/)
  assert.equal(queryItems[0].visibilityMaskStatus, 'ALL_ZERO_UNAVAILABLE')

  assert.equal(candidateItems.length, 2)
  assert.equal(candidateItems[0].collection, 'CONFIRMED_TRACKLET')
  assert.match(candidateItems[0].imageUrl || '', /\/identity\/crop\/tracklets\/trk_0001/)
  assert.equal(candidateItems[1].collection, 'STATIC_REFERENCE')
  assert.equal(candidateItems[1].imageUrl, '/api/reference-images/asset_ref_99/file')
  assert.equal(JSON.stringify({ queryItems, candidateItems }).includes('"embedding"'), false)

  const snapshots: ContextSnapshotRecord[] = [
    { frame_id: 0, timestamp_seconds: 0, timestamp_source: 'decoder_pts', capture_status: 'CAPTURED', url: '/ctx/0.jpg' },
    { frame_id: 1800, timestamp_seconds: 60, timestamp_source: 'decoder_pts', capture_status: 'CAPTURED', url: '/ctx/60.jpg' },
    { frame_id: 2400, timestamp_seconds: 80, timestamp_source: 'decoder_pts', capture_status: 'WRITE_FAILED', url: null },
  ]
  assert.equal(findClosestContextSnapshot(snapshots, 70.0)?.frame_id, 1800)

  assert.ok(formatCandidateTypeLabel('PLAYER_REAPPEARANCE_CANDIDATE').includes('Player'))
  assert.ok(formatGalleryTypeLabel('STATIC_REFERENCE').includes('Static'))
  assert.ok(describeConflictCode('ALL_ZERO_UNAVAILABLE').includes('unmasked'))
})

test('Prompt 06 API client helpers construct exact requests, handle CAUSAL/RETROSPECTIVE modes, and surface errors cleanly', async () => {
  const calls: Array<{ url: string; method: string; body?: any }> = []
  const originalFetch = globalThis.fetch

  let forceNextError = false
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    calls.push({
      url: String(input),
      method: init?.method || 'GET',
      body: init?.body ? JSON.parse(String(init.body)) : undefined,
    })
    if (forceNextError) {
      return new Response(JSON.stringify({ detail: 'Simulated review persistence error' }), {
        status: 409,
        headers: { 'Content-Type': 'application/json' },
      })
    }
    return new Response(JSON.stringify({ ok: true, candidates: [], total: 0, initialized: true }), {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
    })
  }) as typeof fetch

  try {
    await fetchIdentityMemorySummary('m_1')
    assert.equal(calls[0].url, '/api/matches/m_1/identity-memory')

    await runJobReconciliation('m_1', 'j_1', {
      reconciliation_mode: 'RETROSPECTIVE',
      max_short_window_seconds: 45,
      top_k: 5,
      force_rebuild: true,
    })
    assert.equal(calls[1].url, '/api/matches/m_1/jobs/j_1/identity/reconciliation')
    assert.equal(calls[1].method, 'POST')
    assert.equal(calls[1].body.reconciliation_mode, 'RETROSPECTIVE')

    await fetchReconciliationStatus('m_1', 'j_1')
    assert.equal(calls[2].url, '/api/matches/m_1/jobs/j_1/identity/reconciliation/status')

    await fetchReconciliationCandidates('m_1', 'j_1', {
      candidate_type: 'PLAYER_REAPPEARANCE_CANDIDATE',
      tracklet_id: 'trk_0005',
      eligible_only: true,
      has_conflict: false,
      limit: 50,
      offset: 50,
    })
    assert.equal(
      calls[3].url,
      '/api/matches/m_1/jobs/j_1/identity/reconciliation/candidates?tracklet_id=trk_0005&candidate_type=PLAYER_REAPPEARANCE_CANDIDATE&eligible_only=true&has_conflict=false&limit=50&offset=50'
    )

    await fetchReconciliationCandidateDetail('m_1', 'j_1', 'rc_1')
    assert.equal(calls[4].url, '/api/matches/m_1/jobs/j_1/identity/reconciliation/candidates/rc_1')

    await fetchEvidenceSamples('m_1', 'j_1', { tracklet_id: 'trk_0005', limit: 10 })
    assert.equal(calls[5].url, '/api/matches/m_1/jobs/j_1/identity/evidence-samples?tracklet_id=trk_0005&limit=10')

    await fetchEvidenceContactSheets('m_1', 'j_1', { offset: 0, limit: 4 })
    assert.equal(calls[6].url, '/api/matches/m_1/jobs/j_1/identity/evidence-contact-sheets?offset=0&limit=4')

    await fetchContextSnapshots('m_1', 'j_1')
    assert.equal(calls[7].url, '/api/matches/m_1/jobs/j_1/context-snapshots')

    await submitIdentityReview('m_1', {
      track_id: 5,
      job_id: 'j_1',
      action: 'confirm',
      candidate_id: 'rc_1',
      assigned_player_id: 'plr_10',
      notes: 'Matched jersey #10',
      reviewer: 'Analyst',
    })
    assert.equal(calls[8].url, '/api/matches/m_1/reviews')
    assert.equal(calls[8].body.candidate_id, 'rc_1')

    forceNextError = true
    await assert.rejects(
      () =>
        submitIdentityReview('m_1', {
          track_id: 5,
          job_id: 'j_1',
          action: 'reject',
          candidate_id: 'rc_1',
        }),
      (err: any) => err instanceof ApiError && err.status === 409
    )
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('Prompt 08 long-gap tracklet candidate canonical resolution gates and API client routes', async () => {
  const trackletCandVerified = makeCandidate({
    candidate_id: 'rc_gap_218_104',
    candidate_type: 'TRACKLET_REAPPEARANCE_CANDIDATE',
    decision_state: 'TRACKLET_REAPPEARANCE_CANDIDATE',
    target_player_id: null,
    target_player_name: null,
    target_tracklet_id: 'trk_0104',
    source_gallery_type: 'RECENT_ROLLING_MEMORY',
    canonical_resolution: {
      eligible_for_canonical_assignment: true,
      resolution_status: 'VERIFIED_SOURCE_PLAYER',
      blocked_reasons: [],
      required_action: 'manual_assign',
      resolved_player_id: 'plr_10',
      resolved_player_name: 'Marcus #10',
      resolved_jersey_number: '10',
      resolved_team_id: 'team_a',
      resolved_team_name: 'Alpha FC',
      anchor_tracklet_id: 'trk_0104',
      anchor_review_id: 'rev_104',
      anchor_lifecycle_state: 'MANUALLY_ASSIGNED',
      overlapping_tracklets: [],
    },
  })
  const capVerified = getSupportedActionsForCandidate(trackletCandVerified, false)
  assert.equal(capVerified.canConfirm, false)
  assert.equal(capVerified.canApproveResolvedCanonical, true)
  assert.equal(capVerified.resolvedCanonicalPlayerId, 'plr_10')

  const trackletCandUnverified = makeCandidate({
    ...trackletCandVerified,
    canonical_resolution: {
      eligible_for_canonical_assignment: false,
      resolution_status: 'UNVERIFIED_SOURCE_TRACKLET',
      blocked_reasons: ['UNVERIFIED_SOURCE_TRACKLET'],
      required_action: null,
      resolved_player_id: null,
      overlapping_tracklets: [],
    },
  })
  const capUnverified = getSupportedActionsForCandidate(trackletCandUnverified, false)
  assert.equal(capUnverified.canApproveResolvedCanonical, false)
  assert.match(capUnverified.resolvedCanonicalDisabledReason || '', /no human-verified canonical player mapping/i)

  const urls: string[] = []
  const originalFetch = globalThis.fetch
  globalThis.fetch = (async (input: string | URL | Request) => {
    urls.push(String(input))
    return new Response(JSON.stringify({ tracklets: [], total: 0, limit: 50, offset: 0, initialized: true }), {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
    })
  }) as typeof fetch

  try {
    await fetchCanonicalPlayerMapping('m_night', 'job_e9')
    assert.equal(urls[0], '/api/matches/m_night/canonical-players?job_id=job_e9')

    await fetchTracklets('m_night', { job_id: 'job_e9', assigned_status: 'unassigned', limit: 50, offset: 0 })
    assert.equal(
      urls[1],
      '/api/matches/m_night/tracklets?job_id=job_e9&assigned_status=unassigned&limit=50&offset=0'
    )
  } finally {
    globalThis.fetch = originalFetch
  }
})

// Phase 9B frontend logic tests (T1–T35). Browser verification of the same behaviour lives in e2e/phase9b.e2e.mjs.
import assert from 'node:assert/strict'
import test from 'node:test'

import {
  comparisonColumns,
  comparisonStatus,
  createSyncController,
  maxPanes,
  SYNC_TOLERANCE_SECONDS,
  syncCompatibility,
  type ComparableOutput,
  type MediaLike,
} from '../src/lib/videoSync.ts'
import {
  aggregateIntervals,
  appearanceStops,
  buildLanes,
  clampViewport,
  clockQualifier,
  gapMarkers,
  laneBounds,
  nextAppearance,
  nextRate,
  normaliseRange,
  panViewport,
  playerKeyAction,
  previousAppearance,
  timelineKeyAction,
  timeToX,
  xToTime,
  zoomViewport,
} from '../src/lib/timelineModel.ts'
import {
  comparisonCandidates,
  modeLifecycle,
  outputStatus,
  rerenderAction,
  VIDEO_MODES,
} from '../src/lib/videoModes.ts'
import { barRows, consolidationRows, gapTable, metricValueText, ratioText, unsupportedMetricRows } from '../src/lib/analyticsModel.ts'
import { findingView, inspectionHeadline, reviewLink } from '../src/lib/inspectorModel.ts'
import {
  assertSingleMatch,
  buildReportMarkdown,
  collectExport,
  csvCell,
  exportCsv,
  exportFilename,
  exportJson,
  ExportIntegrityError,
  exportMetadata,
  parseCsv,
  scrubRecords,
  toCsv,
} from '../src/lib/exportModel.ts'
import { canonicalLabel, canonicalStateLabel, isRosterVerified } from '../src/lib/identityLabels.ts'
import { accuracyDisplay } from '../src/lib/overviewModel.ts'
import { isAbortError, loadWithRetry, mapWithConcurrency } from '../src/lib/loading.ts'
import type { ExportPage, MatchAnalytics, VideoOutputRow } from '../src/types/index.ts'

// ---------------------------------------------------------------------------------------------------------------
// Fakes
// ---------------------------------------------------------------------------------------------------------------
class FakeMedia implements MediaLike {
  currentTime = 0
  duration: number
  paused = true
  playbackRate = 1
  readyState = 4
  seeking = false
  log: string[] = []
  private handlers = new Map<string, Set<() => void>>()
  constructor(duration = 60) {
    this.duration = duration
  }
  play() {
    this.paused = false
    this.log.push('play')
    this.fire('play')
    return Promise.resolve()
  }
  pause() {
    this.paused = true
    this.log.push('pause')
    this.fire('pause')
  }
  addEventListener(type: string, fn: () => void) {
    if (!this.handlers.has(type)) this.handlers.set(type, new Set())
    this.handlers.get(type)!.add(fn)
  }
  removeEventListener(type: string, fn: () => void) {
    this.handlers.get(type)?.delete(fn)
  }
  fire(type: string) {
    for (const fn of [...(this.handlers.get(type) || [])]) fn()
  }
  listenerCount() {
    let n = 0
    for (const s of this.handlers.values()) n += s.size
    return n
  }
}

const out = (over: Partial<ComparableOutput>): ComparableOutput => ({
  key: 'k', mode: 'RAW', matchId: 'match_00000001', jobId: 'job_a', sourceVideoSha256: 'sha_v', frameCount: 1800, fps: 30,
  timing: 'SOURCE_FRAME_RATE_PRESERVED', integrity: 'VERIFIED', label: 'x', ...over,
})

const row = (over: Partial<VideoOutputRow>): VideoOutputRow => ({
  render_id: 'rv_00000000000000000001', mode: 'RAW', integrity_status: 'VERIFIED', download_url: '/api/x', is_current: true,
  output_role: 'CURRENT', freshness: { status: 'CURRENT', changed_dependencies: [] } as any, created_at: '2026-12-01T00:00:00Z',
  job_id: 'job_a', match_id: 'match_00000001', source_video_sha256: 'sha_v', media_timing: { timing: 'SOURCE_FRAME_RATE_PRESERVED' },
  output: { frame_count: 1800, fps: 30 }, ...over,
})

// ---------------------------------------------------------------------------------------------------------------
// Video comparison and synchronisation
// ---------------------------------------------------------------------------------------------------------------
test('T1 RAW, PROPOSED and CANONICAL stay distinct modes; candidates keep each render separate', () => {
  assert.deepEqual(Object.keys(VIDEO_MODES), ['RAW', 'PROPOSED', 'CANONICAL'])
  assert.match(VIDEO_MODES.PROPOSED.description, /Not authoritative/)
  const job = { job_id: 'job_a', videos: [row({}), row({ render_id: 'rv_2', mode: 'PROPOSED' }), row({ render_id: 'rv_3', mode: 'CANONICAL' })] } as any
  const c = comparisonCandidates(job, { available: true, sha256: 'sha_v', frame_count: 1800, fps: 30 }, 'match_00000001')
  assert.deepEqual(c.playable.map((p) => p.output.mode), ['SOURCE', 'RAW', 'PROPOSED', 'CANONICAL'])
})

test('T2 leader drives followers: play, pause and seek are mirrored', () => {
  const leader = new FakeMedia()
  const f1 = new FakeMedia()
  const f2 = new FakeMedia()
  const ctl = createSyncController({ leader, followers: [f1, f2] })
  leader.play()
  assert.equal(f1.paused, false)
  assert.equal(f2.paused, false)
  leader.currentTime = 12.5
  leader.fire('seeked')
  assert.equal(f1.currentTime, 12.5)
  assert.equal(f2.currentTime, 12.5)
  ctl.destroy()
})

test('T3 play/pause synchronisation keeps user intent; follower events never command the leader', () => {
  const leader = new FakeMedia()
  const f = new FakeMedia()
  const ctl = createSyncController({ leader, followers: [f] })
  leader.play()
  leader.pause()
  assert.equal(f.paused, true)
  assert.equal(ctl.state().intent, 'paused')
  f.play() // a follower played directly (e.g. its own control) — the leader must not follow
  assert.equal(leader.paused, true)
  ctl.destroy()
})

test('T4 shared seek clamps to each follower duration and marks a shorter output as ended', () => {
  const leader = new FakeMedia(120)
  const short = new FakeMedia(30)
  const ctl = createSyncController({ leader, followers: [short] })
  leader.currentTime = 45
  leader.fire('seeked')
  assert.equal(short.currentTime, 30)
  assert.deepEqual(ctl.state().endedFollowers, [0])
  ctl.destroy()
})

test('T5 playback rate changes propagate to followers', () => {
  const leader = new FakeMedia()
  const f = new FakeMedia()
  const ctl = createSyncController({ leader, followers: [f] })
  leader.playbackRate = 1.5
  leader.fire('ratechange')
  assert.equal(f.playbackRate, 1.5)
  assert.equal(nextRate(1, 0.25), 1.25)
  assert.equal(nextRate(2, 0.25), 2)
  ctl.destroy()
})

test('T6 drift is corrected only above the documented tolerance, without feedback loops', () => {
  assert.equal(SYNC_TOLERANCE_SECONDS, 0.1)
  const leader = new FakeMedia()
  const f = new FakeMedia()
  const ctl = createSyncController({ leader, followers: [f] })
  leader.currentTime = 10
  f.currentTime = 10.05 // negligible drift
  assert.equal(ctl.check(), 0)
  assert.equal(f.currentTime, 10.05)
  f.currentTime = 10.4
  assert.equal(ctl.check(), 1)
  assert.equal(f.currentTime, 10)
  assert.equal(ctl.check(), 0) // corrected; no repeated reset
  f.seeking = true
  f.currentTime = 15
  assert.equal(ctl.check(), 0) // a seek in progress is never interrupted
  const leaderLog = leader.log.length
  f.fire('seeked')
  f.fire('timeupdate')
  assert.equal(leader.log.length, leaderLog) // follower events never touch the leader
  ctl.destroy()
})

test('T7 buffering pauses the group and resumes; a follower error detaches only that follower', () => {
  const leader = new FakeMedia()
  const f1 = new FakeMedia()
  const f2 = new FakeMedia()
  const ctl = createSyncController({ leader, followers: [f1, f2] })
  leader.play()
  f1.fire('waiting')
  assert.equal(ctl.state().status, 'BUFFERING')
  assert.equal(leader.paused, true)
  assert.equal(ctl.state().intent, 'playing') // an internal pause is not a user pause
  f1.fire('canplay')
  assert.equal(leader.paused, false)
  assert.equal(ctl.state().status, 'PLAYING')
  f2.fire('error')
  assert.deepEqual(ctl.state().erroredFollowers, [1])
  leader.currentTime = 20
  leader.fire('seeked')
  assert.equal(f1.currentTime, 20)
  assert.equal(f2.currentTime, 0) // errored follower is no longer driven
  ctl.destroy()
})

test('T7b an operator pause during an internal buffering pause is honoured (no pause→play inversion)', () => {
  const leader = new FakeMedia()
  const f = new FakeMedia()
  const ctl = createSyncController({ leader, followers: [f] })
  ctl.play()
  assert.equal(leader.paused, false)
  f.fire('waiting') // controller pauses the leader internally; intent stays 'playing'
  assert.equal(leader.paused, true)
  assert.equal(ctl.state().intent, 'playing')
  ctl.pause() // operator presses Pause while the element already looks paused
  assert.equal(ctl.state().intent, 'paused')
  f.fire('canplay') // buffering ends: playback must NOT resume
  assert.equal(leader.paused, true)
  assert.equal(f.paused, true)
  ctl.play()
  assert.equal(leader.paused, false)
  ctl.destroy()
})

test('T8 incompatible media clocks are UNSYNCHRONISED; same-job renders are frame-aligned when re-timed', () => {
  const src = out({ key: 'source', mode: 'SOURCE', jobId: null, timing: null, integrity: 'AVAILABLE' })
  assert.equal(syncCompatibility(src, out({})).status, 'SYNCHRONISED')
  const retimed = out({ timing: 'NOMINAL_FPS_RETIMED' })
  const r = syncCompatibility(src, retimed)
  assert.equal(r.status, 'UNSYNCHRONISED')
  assert.deepEqual(r.reasons, ['NOMINAL_RETIMED_RENDER'])
  assert.equal(syncCompatibility(retimed, out({ key: 'b', mode: 'CANONICAL', timing: 'NOMINAL_FPS_RETIMED' })).status, 'FRAME_ALIGNED')
  assert.deepEqual(syncCompatibility(out({}), out({ timing: null })).reasons, ['MEDIA_TIMING_UNKNOWN'])
  assert.deepEqual(syncCompatibility(out({}), out({ frameCount: 1799 })).reasons, ['FRAME_COUNT_MISMATCH'])
})

test('T9 outputs from different jobs, videos or matches are never synchronised', () => {
  assert.ok(syncCompatibility(out({}), out({ jobId: 'job_b' })).reasons.includes('DIFFERENT_SOURCE_JOB'))
  assert.ok(syncCompatibility(out({}), out({ sourceVideoSha256: 'other' })).reasons.includes('DIFFERENT_SOURCE_VIDEO'))
  assert.ok(syncCompatibility(out({}), out({ matchId: 'match_00000002' })).reasons.includes('DIFFERENT_MATCH'))
  const cmp = comparisonStatus(out({ key: 'a' }), [out({ key: 'b' }), out({ key: 'c', jobId: 'job_b' })])
  assert.equal(cmp.status, 'UNSYNCHRONISED')
  assert.equal(cmp.perFollower.b.status, 'SYNCHRONISED')
})

test('T10 stale outputs stay labelled stale/historical and never appear current', () => {
  const stale = row({ is_current: false, freshness: { status: 'STALE', changed_dependencies: ['canonical_revision'] } as any })
  assert.equal(outputStatus(stale), 'STALE')
  assert.equal(outputStatus(row({ is_current: false })), 'HISTORICAL')
  const job = { videos: [row({ mode: 'CANONICAL', is_current: false, freshness: { status: 'STALE', changed_dependencies: [] } as any })] } as any
  assert.equal(modeLifecycle(job, 'CANONICAL').status, 'STALE')
  assert.equal(modeLifecycle(job, 'RAW').status, 'UNAVAILABLE')
})

test('T11 re-render actions are explicit and reflect lifecycle; running renders block a second request', () => {
  assert.equal(rerenderAction('STALE', 'CANONICAL', true).label, 'Re-render CANONICAL (required)')
  assert.equal(rerenderAction('RENDERING', 'CANONICAL', true).allowed, false)
  assert.equal(rerenderAction('UNAVAILABLE', 'PROPOSED', false).allowed, false)
  const jobs = [{ status: 'running', terminal: false, configuration: { mode: 'CANONICAL' } }]
  assert.equal(modeLifecycle({ videos: [] } as any, 'CANONICAL', jobs).status, 'RENDERING')
  const failed = [{ status: 'failed', terminal: true, configuration: { mode: 'RAW' }, error_message: 'MISSING_SOURCE_VIDEO' }]
  assert.deepEqual(modeLifecycle({ videos: [] } as any, 'RAW', failed), { status: 'FAILED', detail: 'MISSING_SOURCE_VIDEO' })
})

// ---------------------------------------------------------------------------------------------------------------
// Timelines
// ---------------------------------------------------------------------------------------------------------------
const appearances = [
  { tracklet_id: 'trk_0178', job_id: 'j', source_track_id: 178, first_genuine_seconds: 11.6, last_genuine_seconds: 27.366667,
    genuine_interval_count: 2, full_extent: { first_seconds: 11.6, last_seconds: 27.4, synthetic_row_count: 11 },
    genuine_intervals: [{ start_seconds: 11.6, end_seconds: 20 }, { start_seconds: 20.5, end_seconds: 27.4 }] },
  { tracklet_id: 'trk_0438', job_id: 'j', source_track_id: 438, first_genuine_seconds: 55.033, last_genuine_seconds: 60,
    full_extent: { first_seconds: 55.033, last_seconds: 60.03, synthetic_row_count: 0 },
    genuine_intervals: [{ start_seconds: 55.033, end_seconds: 60.03 }] },
]

test('T12 genuine and synthetic observations are separate; gaps say "Not observed", never "left the pitch"', () => {
  const lanes = buildLanes(appearances)
  assert.equal(lanes[0].syntheticRowCount, 11)
  assert.equal(lanes[0].genuine.length, 2)
  assert.deepEqual(lanes[0].extent, { start: 11.6, end: 27.4 })
  const gaps = gapMarkers([{ from_tracklet_id: 'trk_0178', to_tracklet_id: 'trk_0438', from_last_genuine_seconds: 27.366667,
    to_first_genuine_seconds: 55.033, genuine_gap_seconds: 27.666333, gap_kind: 'NOT_OBSERVED' },
  { from_tracklet_id: 'a', to_tracklet_id: 'b', gap_kind: 'TRACKLET_BOUNDARY' }])
  assert.equal(gaps[0].label, 'Not observed')
  assert.equal(gaps[1].label, 'Tracker hand-over')
  assert.ok(!JSON.stringify(gaps).toLowerCase().includes('left'))
})

test('T13 zoom, pan and range selection stay inside bounds', () => {
  const bounds = laneBounds(buildLanes(appearances), 0)
  assert.deepEqual(bounds, { start: 11.6, end: 60.03 })
  const zoomed = zoomViewport(bounds, 0.5, 30, bounds)
  assert.ok(zoomed.end - zoomed.start < bounds.end - bounds.start)
  assert.ok(zoomed.start <= 30 && zoomed.end >= 30)
  const panned = panViewport(zoomed, 10, bounds)
  assert.equal(panned.end, bounds.end)
  assert.deepEqual(clampViewport({ start: -5, end: 100 }, bounds), bounds)
  assert.ok(Math.abs(clampViewport({ start: 20, end: 20.1 }, bounds).end - 20.5) < 1e-9) // minimum span
  assert.deepEqual(normaliseRange(40, 20, bounds), { start: 20, end: 40 })
  assert.equal(normaliseRange(20, 20.01, bounds), null)
})

test('T14 click-to-seek maps pixels to verified media seconds and appearance navigation uses genuine starts', () => {
  const vp = { start: 10, end: 60 }
  assert.equal(xToTime(500, vp, 1000), 35)
  assert.equal(timeToX(35, vp, 1000), 500)
  const stops = appearanceStops(buildLanes(appearances))
  assert.equal(nextAppearance(12, stops)?.seconds, 55.033)
  assert.equal(previousAppearance(55.033, stops)?.seconds, 11.6)
  assert.equal(nextAppearance(60, stops), null)
  assert.equal(clockQualifier(true), 'verified media clock')
  assert.equal(clockQualifier(false), 'NOMINAL (unverified clock)')
})

// ---------------------------------------------------------------------------------------------------------------
// Identities, inspector and analytics
// ---------------------------------------------------------------------------------------------------------------
test('T15 display numbers come only from the backend; re-sorting rows never renumbers', () => {
  const rows = [{ display_player_number: 4 }, { display_player_number: 1 }, { display_player_number: 2 }]
  const labels = rows.map((r) => canonicalLabel(r.display_player_number))
  const sorted = [...rows].sort((a, b) => a.display_player_number - b.display_player_number).map((r) => canonicalLabel(r.display_player_number))
  assert.deepEqual(labels, ['P4', 'P1', 'P2'])
  assert.deepEqual(sorted, ['P1', 'P2', 'P4'])
  assert.equal(canonicalLabel(undefined), 'Unresolved')
})

test('T16 lifecycle and verification: PROVISIONAL is never roster-verified', () => {
  assert.equal(isRosterVerified({ state: 'PROVISIONAL', roster_player_id: 'p1' }), false)
  assert.equal(isRosterVerified({ state: 'VERIFIED', roster_player_id: 'p1' }), true)
  assert.match(canonicalStateLabel('PROVISIONAL'), /not roster-verified/)
})

test('T17 unresolved reasons come from backend codes; unknown codes are never explained', () => {
  const v = findingView({ code: 'MACHINE_UNRESOLVED:INELIGIBLE_EVIDENCE', source: 'PROPOSAL_RUN', detail: [] })
  assert.match(v.explanation, /no eligible appearance evidence/)
  const unknown = findingView({ code: 'SOMETHING_NEW', source: 'X', detail: null })
  assert.equal(unknown.title, 'SOMETHING_NEW')
  assert.match(unknown.explanation, /no further explanation/)
  assert.equal(inspectionHeadline({ findings: [{ code: 'CANNOT_LINK', source: 'AUDIT_LOG', detail: {} }, { code: 'CANONICALLY_UNRESOLVED', source: 'x', detail: null }] }),
    'Unresolved — blocked by a cannot-link')
  assert.equal(inspectionHeadline({ findings: [] }), 'No recorded explanation')
  assert.equal(reviewLink('match_1', { job_id: 'job_a', proposal: { proposal_run_id: 'gpr_1', groups: [{ proposal_group_id: 'pg_1' }] } as any }),
    '/matches/match_1/review?tab=group&job=job_a&run=gpr_1&group=pg_1')
})

const analytics = (over: Partial<MatchAnalytics> = {}): MatchAnalytics => ({
  schema_version: '1.0.0', match_id: 'match_aaaaaaaa', job_id: 'job_d64aec91', proposal_run_id: 'gpr_1',
  proposal_run: { proposal_run_id: 'gpr_1', mode: 'UNASSISTED', profile: 'EXPLORATORY', freshness: { status: 'CURRENT', changed_dependencies: [] }, authoritative: false, experimental: false },
  canonical_revision: 'abc123', canonical_projection_status: 'CURRENT', media_clock: { status: 'DECODER_PTS_VERIFIED', verified: true, note: null },
  provenance: { source_fingerprint: 'f'.repeat(64) } as any,
  counts: {
    source_tracklets: { value: 204, definition: 'd' }, evidence_eligible: { value: 120, definition: 'd' }, evidence_ineligible: { value: 84, definition: 'd' },
    proposal_groups: { value: 9, definition: 'd' }, tracklets_in_proposals: { value: 21, definition: 'd' }, machine_unresolved: { value: 183, definition: 'd' },
    active_canonical_identities: { value: 0, definition: 'd' }, canonically_associated_tracklets: { value: 0, definition: 'd' },
    canonically_unresolved_tracklets: { value: 204, definition: 'd' },
    machine_coverage: { value: 10.29, numerator: 21, denominator: 204, status: 'OK', definition: 'd' },
    machine_coverage_of_eligible: { value: 17.5, numerator: 21, denominator: 120, status: 'OK', definition: 'd' },
    canonical_coverage: { value: 0, numerator: 0, denominator: 204, status: 'OK', definition: 'd' },
    pending_group_reviews: { value: 9, definition: 'd' }, open_conflicts: { value: 0, definition: 'd' },
    active_cannot_links: { value: 0, definition: 'd' }, open_quality_issues: { value: 0, definition: 'd' },
  },
  distributions: {
    resolution: { rows: [{ key: 'MACHINE_GROUPED_ONLY', count: 21 }, { key: 'NEITHER', count: 183 }], total: 204, definition: 'd' },
    evidence_status: { rows: [], total: 204, stale: false, problem: null },
    proposal_group_size: { rows: [{ key: '2', count: 6 }, { key: '3', count: 3 }], total_groups: 9, overlapping_tracklets: [] },
    canonical_membership: { rows: [], total_identities: 0, identities_by_state: {} },
    reappearance_gaps: {
      buckets: [
        { bucket_id: '0_to_2_seconds', label: '0–2s', low_seconds: 0, high_seconds: 2, boundary: '(0, 2)' },
        { bucket_id: '15_to_20_seconds', label: '15–20s (Primary Target)', low_seconds: 15, high_seconds: 20, boundary: '[15, 20)' },
      ],
      gap_definition: 'genuine gap = …',
      series: {
        candidate_relationships: { counts: { '0_to_2_seconds': 81, '15_to_20_seconds': 66 }, count: 147, excluded_non_positive_or_missing: 0, definition: 'd' },
        machine_selected_links: { counts: { '0_to_2_seconds': 6, '15_to_20_seconds': 0 }, count: 6, excluded_non_positive_or_missing: 0, definition: 'd' },
        human_reviewed_identity_gaps: { counts: { '0_to_2_seconds': 0, '15_to_20_seconds': 0 }, count: 0, excluded_non_positive_or_missing: 0, definition: 'd' },
        independently_evaluated: { status: 'NOT_MEASURED', definition: 'd' },
      },
    },
    review_states: { rows: [], error: null, authoritative: false }, dispositions: { rows: [], journal_status: 'EMPTY', authoritative: false, definition: 'd' },
    review_batches: { rows: [] },
    stage_durations: { rows: [{ key: 'stage_1', seconds: 258.591, source: 'CV_PIPELINE_STAGE_TIMER' }], cv_total_seconds: 595.366, peak_vram_mb: 1330.12, errors: [], definition: 'd' },
    unresolved_reasons: { rows: [{ key: 'INELIGIBLE_EVIDENCE', count: 84 }], total: 183, source: 'PROPOSAL_RUN', definition: 'd' },
  },
  consolidation: {
    original_stage9_tracking_ids: 204, machine_proposal_groups: 9, tracklets_in_machine_groups: 21,
    potential_machine_consolidation: { value: 12, status: 'HYPOTHETICAL', formula: 'sum over proposal groups of (group_size - 1)', note: 'Hypothetical.' },
    reviewed_consolidation: { value: 0, formula: 'f', excluded_ambiguous_identities: 0, scope: 's' },
    remaining_identity_units_after_review: 204, remaining_identity_units_note: 'not players', unresolved_tracklets: 204,
    independently_established_player_count: 'NOT_KNOWN',
  },
  long_gap_relationships: { total: 0, rows: [], truncated: false, definition: 'd' },
  unsupported_metrics: { distance_travelled: 'UNAVAILABLE: x', playing_time: 'UNAVAILABLE: y' },
  recognition_accuracy: 'NOT_MEASURED',
  limitations: ['l1'],
  ...over,
})

test('T18 analytics ratios always show numerator and denominator', () => {
  const a = analytics()
  assert.equal(ratioText(a.counts.machine_coverage), '10.29% (21 / 204)')
  assert.equal(ratioText(a.counts.machine_coverage_of_eligible), '17.5% (21 / 120)')
  const bars = barRows(a.distributions.resolution.rows, {}, a.distributions.resolution.total)
  assert.deepEqual(bars.map((b) => b.share), [10.3, 89.7])
  assert.equal(bars[1].fraction, 1)
})

test('T19 potential (hypothetical) and reviewed consolidation are separate rows', () => {
  const rows = consolidationRows(analytics())
  const p = rows.find((r) => r.kind === 'hypothetical')!
  assert.equal(p.value, '12')
  assert.match(p.label, /hypothetical/)
  assert.match(p.note!, /sum over proposal groups/)
  const reviewed = rows.find((r) => r.label.startsWith('Reviewed consolidation'))!
  assert.equal(reviewed.value, '0')
  assert.equal(rows.find((r) => r.kind === 'unknown')!.value, 'NOT_KNOWN')
  const overlapping = analytics()
  overlapping.consolidation.potential_machine_consolidation = { value: null, status: 'NOT_COMPUTED_OVERLAPPING_GROUPS', formula: 'f', note: 'n' }
  assert.equal(consolidationRows(overlapping).find((r) => r.kind === 'hypothetical')!.value, 'Not computed (groups overlap)')
})

test('T20 gap table keeps evaluation bucket boundaries and flags the long-gap strata', () => {
  const t = gapTable(analytics())
  assert.deepEqual(t.map((r) => r.boundary), ['(0, 2)', '[15, 20)'])
  assert.deepEqual(t.map((r) => r.focus), [false, true])
  assert.equal(t[1].label, '15–20s')
  assert.equal(t[1].candidate, 66)
})

test('T21 empty denominators are undefined, never 0 % or 100 %', () => {
  assert.equal(metricValueText({ value: null, numerator: 0, denominator: 0, status: 'UNDEFINED_EMPTY_DENOMINATOR', definition: '' }), 'Undefined (empty denominator)')
  assert.equal(ratioText({ value: null, numerator: null, denominator: null, status: 'UNAVAILABLE', definition: '' }), 'Unavailable')
  assert.deepEqual(barRows([{ key: 'a', count: 0 }], {}, 0)[0].share, null)
})

test('T22 NOT_MEASURED evaluation stays NOT_MEASURED everywhere', () => {
  assert.equal(accuracyDisplay({ evaluation: { real_match_reid_accuracy: 'NOT_MEASURED' } } as any), 'NOT_MEASURED')
  assert.equal(accuracyDisplay(null), 'NOT_MEASURED')
  const md = buildReportMarkdown({ generatedAt: '2026-12-18T00:00:00Z', match: { match_id: 'match_aaaaaaaa' }, sourceVideo: null,
    analytics: analytics(), identities: [], videos: [] })
  assert.match(md, /recognition accuracy is \*\*NOT_MEASURED\*\*/)
  assert.match(md, /Independently evaluated relationships: NOT_MEASURED/)
  assert.ok(!/100\s?%\s?accura/i.test(md))
  assert.equal(unsupportedMetricRows(analytics()).length, 2)
})

// ---------------------------------------------------------------------------------------------------------------
// Exports
// ---------------------------------------------------------------------------------------------------------------
const page = (records: Array<Record<string, unknown>>, offset: number, total: number, fingerprint = 'fp1', over: Partial<ExportPage> = {}): ExportPage => ({
  export_schema_version: '1.0.0', dataset: 'tracklet_mapping', generated_at: '2026-12-18T10:11:12+00:00',
  scope: { match_id: 'match_aaaaaaaa', job_id: 'job_d64aec91', proposal_run_id: 'gpr_52ac461937ff', canonical_revision: 'ea75c6aa99', record_selection: 'ALL_RECORDS', filters: {}, revision_kind: 'CURRENT' },
  provenance: { source_fingerprint: fingerprint, recognition_evaluation: 'NOT_MEASURED' } as any,
  limitations: ['l'], columns: ['tracklet_id', 'note'], total, limit: records.length, offset, records,
  complete: offset + records.length >= total, pinning: 'p', ...over,
})

test('T23 export schema and metadata carry provenance, selection and limitations', async () => {
  const c = await collectExport(async () => page([{ tracklet_id: 'trk_0001', note: 'x' }], 0, 1))
  const meta = exportMetadata('tracklet_mapping', c) as any
  assert.equal(meta.export_schema_version, '1.0.0')
  assert.equal(meta.record_selection, 'All available records')
  assert.equal(meta.provenance.recognition_evaluation, 'NOT_MEASURED')
  assert.match(meta.pinning, /fp1/)
  assert.equal(exportFilename('tracklet_mapping', c.meta, 'csv'),
    'sportsalgo_match_aaaaaaaa_job_d64aec91_tracklet_mapping_rev-ea75c6aa_run-52ac4619_20261218T101112.csv')
})

test('T24 multi-page exports are complete and never stop at the first page', async () => {
  const all = Array.from({ length: 2501 }, (_, i) => ({ tracklet_id: `trk_${String(i).padStart(4, '0')}`, note: null }))
  const calls: number[] = []
  const c = await collectExport(async (offset, limit) => {
    calls.push(offset)
    return page(all.slice(offset, offset + limit), offset, all.length)
  }, { pageSize: 1000 })
  assert.deepEqual(calls, [0, 1000, 2000])
  assert.equal(c.records.length, 2501)
  assert.equal(c.pages, 3)
  await assert.rejects(collectExport(async (offset) => ({ ...page(all.slice(0, 10), offset, 2501), complete: true })),
    (e: unknown) => e instanceof ExportIntegrityError && e.code === 'INCOMPLETE_EXPORT')
})

test('T25 a revision change between pages aborts the export (no mixed revisions)', async () => {
  let n = 0
  await assert.rejects(collectExport(async (offset) => {
    n += 1
    return page([{ tracklet_id: `t${offset}` }], offset, 3, n === 2 ? 'fp2' : 'fp1')
  }, { pageSize: 1 }), (e: unknown) => e instanceof ExportIntegrityError && e.code === 'SOURCE_CHANGED_DURING_EXPORT')
})

test('T26 CSV escaping and spreadsheet formula-injection protection', () => {
  assert.equal(csvCell('=HYPERLINK("http://x")'), `"'=HYPERLINK(""http://x"")"`)
  assert.equal(csvCell('+1'), "'+1")
  assert.equal(csvCell('-cmd'), "'-cmd")
  assert.equal(csvCell('@SUM(A1)'), "'@SUM(A1)")
  assert.equal(csvCell(-1.5), '-1.5') // numbers are values, not text
  assert.equal(csvCell('a,b'), '"a,b"')
  assert.equal(csvCell('line1\nline2'), '"line1\nline2"')
  assert.equal(csvCell(null), '')
  assert.equal(csvCell(['a', 'b']), 'a;b')
  assert.equal(csvCell(true), 'true')
})

test('T27 embedding-like fields are dropped and filesystem paths refused', () => {
  assert.deepEqual(scrubRecords([{ tracklet_id: 't', embedding: [0.1], feature_vector: [1] }]), [{ tracklet_id: 't' }])
  assert.throws(() => scrubRecords([{ p: 'C:\\Users\\x\\video.mp4' }]), (e: unknown) => e instanceof ExportIntegrityError && e.code === 'PATH_IN_EXPORT')
  assert.throws(() => scrubRecords([{ p: '/home/user/data' }]))
})

test('T28 exports never contain another match', () => {
  assert.doesNotThrow(() => assertSingleMatch('match_aaaaaaaa', { a: 'match_aaaaaaaa' }))
  assert.throws(() => assertSingleMatch('match_aaaaaaaa', { a: 'match_bbbbbbbb' }), (e: unknown) => e instanceof ExportIntegrityError && e.code === 'UNRELATED_MATCH_DATA')
})

test('T29 CSV and JSON exports round-trip through parsing', async () => {
  const records = [
    { tracklet_id: 'trk_0001', note: 'plain' },
    { tracklet_id: 'trk_0002', note: 'comma, "quote"\nnewline' },
    { tracklet_id: 'trk_0003', note: '=1+1' },
    { tracklet_id: 'trk_0004', note: null },
  ]
  const c = await collectExport(async () => page(records, 0, records.length))
  const rows = parseCsv(exportCsv(c))
  assert.deepEqual(rows[0], ['tracklet_id', 'note'])
  assert.deepEqual(rows.slice(1).map((r) => r[1]), ['plain', 'comma, "quote"\nnewline', "'=1+1", ''])
  assert.equal(rows.length, 5)
  const doc = JSON.parse(exportJson('tracklet_mapping', c))
  assert.deepEqual(doc.records, records)
  assert.equal(doc.metadata.record_count, 4)
  assert.deepEqual(parseCsv(toCsv(['a'], [{ a: 'x' }])), [['a'], ['x']])
})

// ---------------------------------------------------------------------------------------------------------------
// Loading, cancellation, scale, layout, keyboard, missing artifacts
// ---------------------------------------------------------------------------------------------------------------
test('T30 lazy route chunks retry once before surfacing an error', async () => {
  let n = 0
  const ok = await loadWithRetry(async () => {
    n += 1
    if (n === 1) throw new Error('chunk failed')
    return 'module'
  }, 1, 0, async () => undefined)
  assert.equal(ok, 'module')
  await assert.rejects(loadWithRetry(async () => { throw new Error('gone') }, 1, 0, async () => undefined), /gone/)
})

test('T31 cancellation stops further requests; concurrency is bounded', async () => {
  let inFlight = 0
  let peak = 0
  const res = await mapWithConcurrency(Array.from({ length: 12 }, (_, i) => i), 3, async (i) => {
    inFlight += 1
    peak = Math.max(peak, inFlight)
    await new Promise((r) => setTimeout(r, 2))
    inFlight -= 1
    if (i === 5) throw new Error('missing')
    return i * 2
  })
  assert.ok(peak <= 3)
  assert.equal(res.length, 12)
  assert.equal(res[5].ok, false)
  const ctl = new AbortController()
  let started = 0
  await assert.rejects(mapWithConcurrency(Array.from({ length: 50 }, (_, i) => i), 2, async () => {
    started += 1
    if (started === 3) ctl.abort()
    await new Promise((r) => setTimeout(r, 1))
  }, ctl.signal), (e: unknown) => isAbortError(e))
  assert.ok(started < 10)
  const ctl2 = new AbortController()
  ctl2.abort()
  await assert.rejects(collectExport(async (o) => page([], o, 0), { signal: ctl2.signal }), (e: unknown) => isAbortError(e))
  // controller teardown removes every listener (component unmount)
  const leader = new FakeMedia()
  const f = new FakeMedia()
  const sync = createSyncController({ leader, followers: [f] })
  assert.ok(leader.listenerCount() > 0)
  sync.destroy()
  assert.equal(leader.listenerCount() + f.listenerCount(), 0)
  assert.equal(sync.state().status, 'DESTROYED')
})

test('T32 large timelines render a bounded number of elements', () => {
  const many = Array.from({ length: 20000 }, (_, i) => ({ start: i * 0.04, end: i * 0.04 + 0.033 }))
  const vp = { start: 0, end: 800 }
  const agg = aggregateIntervals(many, vp, 1000, 1)
  assert.ok(agg.length <= 1000, String(agg.length))
  const zoomed = aggregateIntervals(many, { start: 100, end: 101 }, 1000, 1)
  assert.ok(zoomed.length >= 20 && zoomed.length <= 30)
  assert.ok(zoomed.every((iv) => iv.start >= 100 && iv.end <= 101))
})

test('T33 comparison layout: stacked on narrow screens, three panes only on large displays', () => {
  assert.equal(comparisonColumns(2, 390), 1)
  assert.equal(comparisonColumns(2, 768), 2)
  assert.equal(comparisonColumns(3, 1024), 2)
  assert.equal(comparisonColumns(3, 1440), 3)
  assert.equal(maxPanes(1024), 2)
  assert.equal(maxPanes(1440), 3)
})

test('T34 keyboard controls for the player and timeline', () => {
  assert.deepEqual(playerKeyAction(' '), { type: 'toggle' })
  assert.deepEqual(playerKeyAction('l'), { type: 'step', seconds: 5 })
  assert.deepEqual(playerKeyAction('n'), { type: 'appearance', direction: 1 })
  assert.deepEqual(timelineKeyAction('ArrowRight'), { type: 'pan', fraction: 0.1 })
  assert.deepEqual(timelineKeyAction('ArrowLeft', true), { type: 'pan', fraction: -0.5 })
  assert.deepEqual(timelineKeyAction('+'), { type: 'zoom', factor: 0.5 })
  assert.deepEqual(timelineKeyAction('0'), { type: 'reset' })
  assert.equal(timelineKeyAction('x'), null)
})

test('T35 missing and corrupt artifacts are excluded with a reason, never substituted', () => {
  const job = { videos: [row({ integrity_status: 'CORRUPT' }), row({ render_id: 'rv_ok', mode: 'CANONICAL' })] } as any
  const c = comparisonCandidates(job, { available: false, reason: 'SOURCE_VIDEO_FILE_MISSING' }, 'match_00000001')
  assert.deepEqual(c.playable.map((p) => p.output.key), ['rv_ok'])
  assert.equal(c.excluded.length, 2)
  assert.match(c.excluded[0].reason, /SOURCE_VIDEO_FILE_MISSING/)
  assert.match(c.excluded[1].reason, /integrity/)
  assert.equal(syncCompatibility(out({ integrity: 'CORRUPT' }), out({})).reasons[0], 'OUTPUT_NOT_PLAYABLE')
  assert.equal(modeLifecycle({ videos: [row({ integrity_status: 'CORRUPT', is_current: false })] } as any, 'RAW').status, 'CORRUPT')
})

// Phase 9B real-browser integration checks (playwright-core + the system Chrome). Runs against REAL local backends on
// isolated copies and controlled synthetic fixtures. Decisions are committed ONLY on the synthetic fixture store
// (port 4193); real-footage copies are read-only here.
//
//   E2E_OUT=<dir> E2E_FIXTURES=<phase9b fixtures.json> E2E_TOOLS=<dir with servers.sh> node e2e/phase9b.e2e.mjs
//
// Frontends (vite preview -> own backend): 4191 Night Trial 4 copy · 4192 Phase 7A copy · 4193 controlled fixture
// (synthetic MP4) · 4194 Reference Night (513) copy · 4195 800-tracklet synthetic fixture.
import { chromium } from 'playwright-core'
import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'

const OUT = process.env.E2E_OUT || path.resolve('e2e-out-9b')
const FIX = JSON.parse(fs.readFileSync(process.env.E2E_FIXTURES, 'utf8'))
const TOOLS = process.env.E2E_TOOLS
const CHROME = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe'
const NT4 = 'http://localhost:4191'
const P7A = 'http://localhost:4192'
const FXU = 'http://localhost:4193'
const REF = 'http://localhost:4194'
const BIG = 'http://localhost:4195'
const NT4_MATCH = 'match_a09ff1b0'
const NT4_JOB = 'job_d64aec91'
const NT4_RUN = 'gpr_52ac461937ff3e427c3c'
const REF_MATCH = 'match_5e40ba80'
const BIG_MATCH = 'match_d731fbbe'
const REVIEWER = 'Fixture Reviewer (controlled test)'
fs.mkdirSync(path.join(OUT, 'screens'), { recursive: true })
fs.mkdirSync(path.join(OUT, 'downloads'), { recursive: true })

const results = []
const consoleErrors = []
const timings = {}

async function step(name, fn) {
  if (process.env.E2E_ONLY && !new RegExp(process.env.E2E_ONLY).test(name)) return
  const t0 = Date.now()
  try {
    const detail = await fn()
    results.push({ name, ok: true, ms: Date.now() - t0, detail: detail ?? null })
    console.log(`PASS ${name} (${Date.now() - t0} ms)${detail ? ' ' + JSON.stringify(detail) : ''}`)
  } catch (err) {
    results.push({ name, ok: false, ms: Date.now() - t0, error: String(err?.message || err).slice(0, 800) })
    console.log(`FAIL ${name}: ${String(err?.message || err).slice(0, 500)}`)
  }
}
const expect = (cond, message) => { if (!cond) throw new Error(message) }

async function newPage(browser, viewport = { width: 1440, height: 900 }, label = 'desktop') {
  const context = await browser.newContext({ viewport, acceptDownloads: true })
  const page = await context.newPage()
  page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push({ label, url: page.url(), text: m.text().slice(0, 300) }) })
  page.on('pageerror', (e) => consoleErrors.push({ label, url: page.url(), text: `pageerror: ${String(e).slice(0, 300)}` }))
  return { context, page }
}
const shot = (page, name, fullPage = false) => page.screenshot({ path: path.join(OUT, 'screens', `${name}.png`), fullPage })
const text = (page) => page.evaluate(() => document.body.innerText)
const waitText = (page, re, timeout = 60000) => page.waitForFunction((src) => new RegExp(src).test(document.body.innerText), re.source, { timeout })
const api = (page, url) => page.evaluate(async (u) => { const r = await fetch(u); return { status: r.status, body: await r.json().catch(() => null) } }, url)
const videos = (page) => page.evaluate(() => Array.from(document.querySelectorAll('[data-testid="comparison-player"] video')).map((v) => ({
  t: v.currentTime, paused: v.paused, rate: v.playbackRate, ready: v.readyState, err: v.error?.code ?? null, label: v.getAttribute('aria-label') })))
// Range inputs: set the value through the native setter and dispatch 'input' (what a user drag produces).
const setSeek = (page, v) => page.getByRole('slider', { name: 'Shared seek' }).evaluate((el, val) => {
  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(el, String(val))
  el.dispatchEvent(new Event('input', { bubbles: true }))
}, v)
async function phase(name, fn) {
  try { return await fn() } catch (err) { throw new Error(`[${name}] ${String(err?.message || err).slice(0, 300)}`) }
}
const overflow = (page) => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)

async function download(page, clickTarget) {
  const [dl] = await Promise.all([page.waitForEvent('download'), clickTarget.click()])
  const file = path.join(OUT, 'downloads', dl.suggestedFilename())
  await dl.saveAs(file)
  return { name: dl.suggestedFilename(), text: fs.readFileSync(file, 'utf8') }
}

function parseCsv(textIn) {
  const rows = []; let row = []; let cell = ''; let q = false
  for (let i = 0; i < textIn.length; i += 1) {
    const ch = textIn[i]
    if (q) { if (ch === '"') { if (textIn[i + 1] === '"') { cell += '"'; i += 1 } else q = false } else cell += ch }
    else if (ch === '"') q = true
    else if (ch === ',') { row.push(cell); cell = '' }
    else if (ch === '\r' || ch === '\n') { if (ch === '\r' && textIn[i + 1] === '\n') i += 1; row.push(cell); rows.push(row); row = []; cell = '' }
    else cell += ch
  }
  if (cell !== '' || row.length) { row.push(cell); rows.push(row) }
  return rows
}

async function prepareExport(page, dataset) {
  const li = page.locator(`[data-dataset="${dataset}"]`)
  await li.getByRole('button', { name: 'Prepare' }).click()
  await page.locator(`[data-testid="prepared-${dataset}"]`).waitFor({ timeout: 120000 })
  return li
}

async function syncCheck(page, label) {
  await page.locator('[data-testid="comparison-player"] video').first().waitFor()
  await page.waitForFunction(() => Array.from(document.querySelectorAll('[data-testid="comparison-player"] video')).every((v) => v.readyState >= 1), null, { timeout: 120000 })
  await page.getByRole('button', { name: /Play all/ }).click()
  await page.waitForTimeout(2500)
  const playing = await videos(page)
  await page.getByRole('button', { name: /Pause all/ }).click()
  await page.waitForTimeout(500)
  const paused = await videos(page)
  const spread = (vs) => Math.max(...vs.map((v) => v.t)) - Math.min(...vs.map((v) => v.t))
  expect(playing.every((v) => v.t > 0.3 && !v.err), `${label}: not all panes advanced ${JSON.stringify(playing)}`)
  expect(paused.every((v) => v.paused), `${label}: not all panes paused`)
  expect(spread(paused) <= 0.15, `${label}: drift ${spread(paused).toFixed(3)} s after pause`)
  await setSeek(page, 12.5)
  await page.waitForTimeout(1500)
  const seeked = await videos(page)
  expect(seeked.every((v) => Math.abs(v.t - 12.5) <= 0.15), `${label}: shared seek ${JSON.stringify(seeked.map((v) => v.t))}`)
  await page.getByRole('combobox', { name: 'Playback speed' }).selectOption('1.5')
  await page.getByRole('button', { name: /Play all/ }).click()
  await page.waitForTimeout(1500)
  const rated = await videos(page)
  await page.getByRole('button', { name: /Pause all/ }).click()
  expect(rated.every((v) => v.rate === 1.5), `${label}: rate not propagated ${JSON.stringify(rated.map((v) => v.rate))}`)
  const status = await page.locator('[data-testid="sync-status"]').innerText()
  return { panes: playing.length, max_drift_after_pause_s: Number(spread(paused).toFixed(3)), seek_times: seeked.map((v) => Number(v.t.toFixed(3))), status: status.split('\n')[0] }
}

const browser = await chromium.launch({ executablePath: CHROME, headless: true })

// ================================================================================== §20 latency (fresh browser contexts)
await step('P latency: shell, content, overview, analytics, review queue, first crop, playable video (NT4 + Reference Night)', async () => {
  const out = {}
  for (const [label, base, match, extra] of [['nt4', NT4, NT4_MATCH, `?job=${NT4_JOB}&run=${NT4_RUN}`], ['ref513', REF, REF_MATCH, '']]) {
    const { context, page } = await newPage(browser)
    const js = []
    page.on('response', (r) => { if (r.url().endsWith('.js')) js.push(r.url()) })
    const t0 = Date.now()
    await page.goto(`${base}/matches/${match}/analysis${extra}`)
    await page.locator('aside, nav').first().waitFor()
    const shell = Date.now() - t0
    await page.locator('h1').first().waitFor()
    const content = Date.now() - t0
    await phase(`${label} overview`, () => waitText(page, /Machine proposals \(not authoritative\)/, 180000))
    const overview = Date.now() - t0
    await phase(`${label} analytics`, () => page.locator('[data-testid="match-analytics"]').waitFor({ timeout: 180000 }))
    const analytics = Date.now() - t0
    const initialJs = js.length
    const runs = (await api(page, `${base}/api/matches/${match}/overview`)).body?.machine_proposals?.selected_proposal_run_id
    if (!runs) {   // no proposal run on this copy: queue and crops are not applicable (recorded, not faked)
      out[label] = { shell_ms: shell, first_content_ms: content, overview_ms: overview, analytics_ms: analytics, initial_js_requests: initialJs,
        review_queue_ms: 'NOT_APPLICABLE_NO_PROPOSAL_RUN', first_crop_ms: 'NOT_APPLICABLE_NO_PROPOSAL_RUN' }
      const v0 = Date.now()
      await page.goto(`${base}/matches/${match}/videos`)
      await phase(`${label} playable video`, () => page.waitForFunction(() => Array.from(document.querySelectorAll('video')).some((v) => v.readyState >= 2), null, { timeout: 180000 }))
      out[label].video_playable_ms = Date.now() - v0
      await context.close()
      continue
    }
    const q0 = Date.now()
    await page.goto(`${base}/matches/${match}/review?tab=group${extra ? `&job=${NT4_JOB}&run=${NT4_RUN}` : ''}`)
    await phase(`${label} queue`, () => waitText(page, /\d+–\d+ of \d+/, 180000))
    const queue = Date.now() - q0
    await page.locator('ul button').filter({ hasText: /G00/ }).first().click()
    const c0 = Date.now()
    await phase(`${label} first crop`, () => page.waitForFunction(() => Array.from(document.querySelectorAll('img[alt*="crop at frame"]')).some((i) => i.complete && i.naturalWidth > 0), null, { timeout: 120000 }))
    const crop = Date.now() - c0
    const v0 = Date.now()
    await page.goto(`${base}/matches/${match}/videos`)
    await phase(`${label} playable video`, () => page.waitForFunction(() => Array.from(document.querySelectorAll('video')).some((v) => v.readyState >= 2), null, { timeout: 180000 }))
    const video = Date.now() - v0
    out[label] = { shell_ms: shell, first_content_ms: content, overview_ms: overview, analytics_ms: analytics, initial_js_requests: initialJs, review_queue_ms: queue, first_crop_ms: crop, video_playable_ms: video }
    await context.close()
  }
  timings.latency = out
  return out
})

// ================================================================================== Night Trial 4 (read-only)
await step('N1 NT4 analytics: counts, denominators, hypothetical consolidation, gap strata, table views', async () => {
  const { context, page } = await newPage(browser)
  await page.goto(`${NT4}/matches/${NT4_MATCH}/analysis?job=${NT4_JOB}&run=${NT4_RUN}`)
  const panel = page.locator('[data-testid="match-analytics"]')
  await panel.waitFor({ timeout: 180000 })
  const body = await panel.innerText()
  for (const needle of ['Stage 9 tracklets', '204', 'Evidence-eligible', '120', 'Proposal groups', '9', 'Tracklets in proposals', '21', '183',
    '10.29% (21 / 204)', '17.5% (21 / 120)', 'NOT_MEASURED', 'hypothetical', 'NOT_KNOWN', '(0, 2)', '[15, 20)', 'Not a player count']) {
    expect(body.includes(needle), `analytics text missing "${needle}"`)
  }
  const cons = await page.locator('[data-testid="consolidation-table"]').innerText()
  expect(/Potential machine consolidation \(hypothetical\)\s*hypothetical\s*12/.test(cons), `potential consolidation row: ${cons.slice(0, 300)}`)
  expect(/Reviewed consolidation[^\n]*\n?[^\n]*\s0\b/.test(cons), 'reviewed consolidation not 0')
  await page.getByRole('button', { name: 'Show table' }).first().click()
  await waitText(page, /Show bars/)
  const gaps = await page.locator('[data-testid="gap-table"]').innerText()
  expect(/Candidate relationships/.test(gaps) && /Human-reviewed identity gaps/.test(gaps), 'gap table headers')
  await page.locator('[data-testid="long-gaps"] summary').click()
  await shot(page, 'N1_nt4_analytics', true)
  await context.close()
  return { potential_consolidation: 12 }
})

await step('N2 NT4 comparison: source vs PROPOSED synchronised; G002 timeline drives the player', async () => {
  const { context, page } = await newPage(browser)
  const v = await api(page, `${NT4}/api/matches/${NT4_MATCH}/videos`)
  const render = v.body.jobs[0].videos.find((r) => r.mode === 'PROPOSED' && r.proposal_run_id === NT4_RUN && r.is_current)
  expect(render, 'no current PROPOSED render for the 9-group run')
  const groups = await api(page, `${NT4}/api/matches/${NT4_MATCH}/identity/grouping-proposals/runs/${NT4_RUN}/groups?limit=50`)
  const g2 = groups.body.groups.find((g) => g.proposal_label === 'G002')
  await page.goto(`${NT4}/matches/${NT4_MATCH}/videos?job=${NT4_JOB}&run=${NT4_RUN}&panes=source,${render.render_id}&group=${g2.proposal_group_id}`)
  await page.locator('[data-testid="sync-status"]').waitFor({ timeout: 120000 })
  expect(/SYNCHRONISED/.test(await page.locator('[data-testid="sync-status"]').innerText()), 'not synchronised')
  const sync = await syncCheck(page, 'nt4')
  await waitText(page, /G002 \(machine proposal — not authoritative\)/, 120000)
  await page.getByRole('button', { name: 'Reset view' }).click()
  await setSeek(page, 0)
  await page.waitForTimeout(800)
  await page.getByRole('button', { name: 'Next appearance' }).first().click()
  await page.waitForTimeout(1500)
  const after = await videos(page)
  expect(after.every((x) => Math.abs(x.t - 11.6) < 0.15), `next appearance seek ${JSON.stringify(after)}`)
  await page.getByRole('button', { name: 'Next appearance' }).first().click()
  await page.waitForTimeout(1500)
  const after2 = await videos(page)
  expect(after2.every((x) => Math.abs(x.t - 55.033) < 0.15), `second appearance seek ${JSON.stringify(after2.map((x) => x.t))}`)
  const body = await text(page)
  expect(/verified media clock/.test(body) && /Not observed|not observed/.test(body), 'clock / gap labels missing')
  await shot(page, 'N2_nt4_comparison_g002')
  await context.close()
  return { ...sync, appearance_seeks: [after[0].t, after2[0].t] }
})

await step('N3 NT4 tracklet inspector: backend reason codes; grouped tracklet links to Human Review', async () => {
  const { context, page } = await newPage(browser)
  await page.goto(`${NT4}/matches/${NT4_MATCH}/inspect?job=${NT4_JOB}&tracklet=trk_0007&run=${NT4_RUN}`)
  await page.locator('[data-testid="inspector-headline"]').waitFor({ timeout: 120000 })
  const head = await page.locator('[data-testid="inspector-headline"]').innerText()
  expect(/no eligible appearance evidence/i.test(head), `headline ${head}`)
  const findings = await page.locator('[data-testid="inspector-findings"]').innerText()
  expect(/INELIGIBLE_EVIDENCE/.test(findings) && /source: PROPOSAL_RUN/.test(findings), 'machine reason code missing')
  await shot(page, 'N3_inspector_ineligible')
  await page.goto(`${NT4}/matches/${NT4_MATCH}/inspect?job=${NT4_JOB}&tracklet=trk_0178&run=${NT4_RUN}`)
  await page.locator('[data-testid="inspector-headline"]').waitFor({ timeout: 120000 })
  const link = page.getByRole('link', { name: 'Open in Human Review' })
  expect(await link.count() === 1, 'no Human Review link for a grouped tracklet')
  const rels = await page.locator('[data-testid="inspector-relationships"]').innerText()
  expect(/SELECTED/.test(rels), 'relationship decisions missing')
  await page.getByRole('button', { name: /first genuine/ }).click()
  await page.waitForTimeout(1500)
  const t = await page.evaluate(() => document.querySelector('figure video')?.currentTime ?? null)
  expect(t !== null && Math.abs(t - 11.6) < 0.1, `inspector seek ${t}`)
  await link.click()
  await waitText(page, /Appearance timeline/, 120000)
  expect(/G002/.test(await text(page)), 'Human Review did not open the group')
  await context.close()
  return { seek_seconds: t }
})

await step('N4 NT4 exports: match summary and tracklet mapping (204) with provenance; CSV parses', async () => {
  const { context, page } = await newPage(browser)
  await page.goto(`${NT4}/matches/${NT4_MATCH}/exports`)
  await page.locator('[data-testid="export-datasets"]').waitFor({ timeout: 120000 })
  await page.getByRole('combobox', { name: 'Export proposal run' }).selectOption(NT4_RUN)
  const li = await prepareExport(page, 'tracklet_mapping')
  expect(/204 records/.test(await li.innerText()), 'tracklet mapping not 204 records')
  const csv = await download(page, li.getByRole('button', { name: 'Download CSV' }))
  const rows = parseCsv(csv.text)
  expect(rows.length === 205, `CSV rows ${rows.length}`)
  const col = rows[0].indexOf('proposal_group_label')
  expect(rows.slice(1).filter((r) => r[col]).length === 21, 'grouped rows not 21')
  expect(/^sportsalgo_match_a09ff1b0_job_d64aec91_tracklet_mapping_rev-[0-9a-f]{8}_run-52ac4619_\d{8}T\d{6}\.csv$/.test(csv.name), `filename ${csv.name}`)
  const meta = await download(page, li.getByRole('button', { name: 'CSV metadata (JSON)' }))
  const m = JSON.parse(meta.text)
  expect(m.provenance.source_fingerprint && m.provenance.recognition_evaluation === 'NOT_MEASURED' && m.record_count === 204, 'metadata incomplete')
  const sli = await prepareExport(page, 'match_summary')
  const js = JSON.parse((await download(page, sli.getByRole('button', { name: 'Download JSON' }))).text)
  const metric = (k) => js.records.find((r) => r.metric === k)?.value
  expect(metric('source_tracklets') === 204 && metric('evidence_eligible') === 120 && metric('proposal_groups') === 9 && metric('potential_machine_consolidation') === 12, 'summary values')
  expect(!/[A-Za-z]:\\\\|sportsalgo_local|embedding/i.test(JSON.stringify(js)), 'path or embedding in export')
  await shot(page, 'N4_exports_nt4')
  await context.close()
  return { csv: csv.name, rows: rows.length - 1, fingerprint: m.provenance.source_fingerprint.slice(0, 16) }
})

// ================================================================================== Phase 7A (read-only)
await step('R1 7A register: P1–P4 preserved, P1 timeline seeks to its three appearances, 3-output comparison', async () => {
  const { context, page } = await newPage(browser)
  await page.goto(`${P7A}/matches/${NT4_MATCH}/identities`)
  await page.locator('[data-testid="identity-register"]').waitFor({ timeout: 120000 })
  const reg = await page.locator('[data-testid="identity-register"]').innerText()
  for (const p of ['P1', 'P2', 'P3', 'P4']) expect(reg.includes(p), `${p} missing`)
  expect(/PROVISIONAL/.test(reg) && !/roster-verified/.test(reg), 'lifecycle labels')
  const audit = await api(page, `${P7A}/api/matches/${NT4_MATCH}/exports/review_history`)
  const events = audit.body.records.filter((r) => r.record_kind === 'IDENTITY_EVENT')
  const cannot = events.filter((r) => r.type === 'cannot_link_tracklets').length
  expect(events.length === 8 && cannot === 3, `audit ${events.length} / cannot-links ${cannot}`)
  const ids = await api(page, `${P7A}/api/matches/${NT4_MATCH}/canonical-identities`)
  const p1 = ids.body.identities.find((i) => i.display_player_number === 1)
  await page.getByRole('button', { name: 'P1', exact: true }).click()
  await page.locator('svg[role="application"]').waitFor({ timeout: 120000 })
  const body = await text(page)
  expect(/27\.7 s/.test(body) && /18\.7 s/.test(body), 'P1 gaps 27.7 / 18.7 not shown')
  const seeks = []
  await page.waitForFunction(() => (document.querySelector('figure video')?.readyState ?? 0) >= 1, null, { timeout: 120000 })
  for (let k = 0; k < 3; k += 1) {
    await page.getByRole('button', { name: 'Next appearance' }).first().click()
    await page.waitForTimeout(1500)
    seeks.push(await page.evaluate(() => document.querySelector('figure video')?.currentTime ?? null))
  }
  expect(Math.abs(seeks[0] - 11.6) < 0.1, `first appearance ${seeks[0]}`)
  expect(seeks[1] > 27.366 + 27.6 && seeks[2] > seeks[1], `appearance order ${seeks}`)
  await shot(page, 'R1_7a_P1_timeline', true)
  // Register export (canonical identity register) for the reviewed workspace
  await page.goto(`${P7A}/matches/${NT4_MATCH}/exports`)
  await page.locator('[data-testid="export-datasets"]').waitFor({ timeout: 120000 })
  const li = await prepareExport(page, 'canonical_identities')
  const csv = parseCsv((await download(page, li.getByRole('button', { name: 'Download CSV' }))).text)
  const h = csv[0]
  const recs = csv.slice(1).map((r) => Object.fromEntries(h.map((k, i) => [k, r[i]])))
  expect(recs.length === 4 && recs.map((r) => r.display_label).sort().join() === 'P1,P2,P3,P4', 'register export identities')
  const r1 = recs.find((r) => r.display_label === 'P1')
  expect(r1.canonical_identity_id === p1.canonical_identity_id && r1.member_tracklet_ids === 'trk_0178;trk_0438;trk_0765', `P1 row ${JSON.stringify(r1)}`)
  expect(Math.abs(Number(r1.longest_unobserved_gap_seconds) - 27.667) < 0.01, 'P1 longest gap')
  // 3-output comparison at the same media time
  await page.goto(`${P7A}/matches/${NT4_MATCH}/videos?identity=${p1.canonical_identity_id}`)
  const vv = await api(page, `${P7A}/api/matches/${NT4_MATCH}/videos`)
  const prop = vv.body.jobs[0].videos.find((r) => r.mode === 'PROPOSED')
  const can = vv.body.jobs[0].videos.find((r) => r.mode === 'CANONICAL')
  await page.goto(`${P7A}/matches/${NT4_MATCH}/videos?identity=${p1.canonical_identity_id}&panes=source,${prop.render_id},${can.render_id}`)
  await page.locator('[data-testid="sync-status"]').waitFor({ timeout: 120000 })
  const sync = await syncCheck(page, '7a-3pane')
  expect(sync.panes === 3, 'three panes expected at 1440 px')
  await shot(page, 'R1_7a_three_outputs')
  await context.close()
  return { audit_events: events.length, cannot_links: cannot, p1_seeks: seeks.map((s) => Number(s.toFixed(3))), sync }
})

// ================================================================================== Reference Night + large fixture (scale)
await step('S1 Reference Night (513): analytics, register, timeline, complete export; 800-tracklet multi-page export', async () => {
  const { context, page } = await newPage(browser)
  const t0 = Date.now()
  await page.goto(`${REF}/matches/${REF_MATCH}/analysis`)
  await page.locator('[data-testid="match-analytics"]').waitFor({ timeout: 180000 })
  const analyticsMs = Date.now() - t0
  expect(/Stage 9 tracklets\s*513/.test(await page.locator('[data-testid="match-analytics"]').innerText()), '513 tracklets')
  await page.goto(`${REF}/matches/${REF_MATCH}/exports?pageSize=200`)
  await page.locator('[data-testid="export-datasets"]').waitFor({ timeout: 120000 })
  const e0 = Date.now()
  const li = await prepareExport(page, 'tracklet_mapping')
  const exportMs = Date.now() - e0
  const info = await li.innerText()
  expect(/513 records/.test(info) && /3 page\(s\)/.test(info), `ref export ${info.slice(0, 200)}`)
  const rows = parseCsv((await download(page, li.getByRole('button', { name: 'Download CSV' }))).text)
  expect(rows.length === 514 && new Set(rows.slice(1).map((r) => r[1])).size === 513, 'ref CSV incomplete or duplicated')
  await page.goto(`${BIG}/matches/${BIG_MATCH}/exports?pageSize=300`)
  await page.locator('[data-testid="export-datasets"]').waitFor({ timeout: 120000 })
  const b0 = Date.now()
  const bl = await prepareExport(page, 'tracklet_mapping')
  const bigMs = Date.now() - b0
  expect(/800 records/.test(await bl.innerText()) && /3 page\(s\)/.test(await bl.innerText()), 'large export not 800 over 3 pages')
  const pl = await prepareExport(page, 'proposal_groups')
  expect(/400 records/.test(await pl.innerText()), 'large proposal groups not 400')
  await page.goto(`${BIG}/matches/${BIG_MATCH}/videos`)
  await page.waitForFunction(() => (document.querySelector('select[aria-label="Navigate by proposal group"]')?.options.length ?? 0) > 1, null, { timeout: 120000 })
  const groupsOffered = await page.getByRole('combobox', { name: 'Navigate by proposal group' }).locator('option').count()
  const truncNote = await page.locator('[data-testid="groups-truncated"]').innerText()
  expect(/first 200 of 400 groups/.test(truncNote), `selector truncation not disclosed: ${truncNote}`)
  await shot(page, 'S1_large_videos')
  await context.close()
  return { ref_analytics_ms: analyticsMs, ref_export_ms: exportMs, large_export_ms: bigMs, large_groups_in_selector: groupsOffered - 1 }
})

// ================================================================================== Controlled fixture: identity operations
const OPS = FIX.match_ops
const opsMatch = OPS.match_id
async function identitiesState(page) {
  const r = await api(page, `${FXU}/api/matches/${opsMatch}/canonical-identities?state=PROVISIONAL,VERIFIED,AMBIGUOUS,RETIRED,SUPERSEDED&limit=50`)
  return r.body.identities.map((i) => ({ n: i.display_player_number, state: i.state, cid: i.canonical_identity_id,
    members: (i.members || []).map((m) => m.tracklet_id).sort().join(','), roster: i.roster_player_id || null }))
}
async function openIdentity(page, n) {
  await page.goto(`${FXU}/matches/${opsMatch}/identities`)
  await page.locator('[data-testid="identity-register"]').waitFor({ timeout: 120000 })
  await page.getByRole('button', { name: `P${n}`, exact: true }).first().click()
  await page.locator('svg[role="application"]').waitFor({ timeout: 120000 })
}
async function runOp(page, button, configure, { expectValid = true } = {}) {
  await page.getByRole('button', { name: button }).click()
  const dialog = page.getByRole('dialog')
  await dialog.getByPlaceholder('Your name', { exact: true }).fill(REVIEWER)
  await configure(dialog)
  await dialog.getByRole('button', { name: 'Preview (dry run)' }).click()
  await page.waitForFunction(() => /Dry run:|IDENTITY_CONFLICT|CANNOT_LINK|refused|409/i.test(document.querySelector('[role="dialog"]')?.innerText || ''), null, { timeout: 60000 })
  const commit = dialog.getByRole('button', { name: /^Commit as / })
  const disabled = await commit.isDisabled()
  const preview = await dialog.innerText()
  if (!expectValid) {
    expect(disabled, 'commit enabled for an invalid operation')
    await dialog.getByRole('button', { name: 'Cancel' }).click()
    return preview
  }
  expect(!disabled, `commit disabled: ${preview.slice(0, 300)}`)
  await commit.click()
  await waitText(page, /COMMITTED|committed/, 60000)
  return preview
}

await step('I1 explicit CANONICAL render from the browser (never automatic)', async () => {
  const { context, page } = await newPage(browser)
  await page.goto(`${FXU}/matches/${opsMatch}/videos`)
  const mode = page.locator('[data-testid="mode-CANONICAL"]')
  await mode.waitFor({ timeout: 120000 })
  expect(await mode.getAttribute('data-lifecycle') === 'UNAVAILABLE', 'canonical output existed before an explicit request')
  await mode.getByRole('button', { name: /Render CANONICAL/ }).click()
  await page.getByRole('dialog').getByRole('button', { name: 'Start render' }).click()
  await waitText(page, /CANONICAL render (CREATED|DEDUPLICATED|submitted)/i, 60000)
  await page.waitForFunction(() => document.querySelector('[data-testid="mode-CANONICAL"]')?.getAttribute('data-lifecycle') === 'CURRENT', null, { timeout: 600000, polling: 2000 })
  await shot(page, 'I1_canonical_rendered')
  await context.close()
})

await step('C2 fixture comparison: source + RAW + CANONICAL synchronised (verified CFR clock); responsive layouts', async () => {
  const { context, page } = await newPage(browser)
  const vv = await api(page, `${FXU}/api/matches/${opsMatch}/videos`)
  const raw = vv.body.jobs[0].videos.find((r) => r.mode === 'RAW' && r.is_current)
  const can = vv.body.jobs[0].videos.find((r) => r.mode === 'CANONICAL' && r.is_current)
  const url = `${FXU}/matches/${opsMatch}/videos?panes=source,${raw.render_id},${can.render_id}`
  await page.goto(url)
  await page.locator('[data-testid="sync-status"]').waitFor({ timeout: 120000 })
  const sync = await syncCheck(page, 'fixture-3pane')
  expect(sync.panes === 3 && /SYNCHRONISED/.test(sync.status), 'expected 3 synchronised panes')
  const layouts = {}
  for (const w of [1440, 1024, 768, 390]) {
    await page.setViewportSize({ width: w, height: 900 })
    await page.waitForTimeout(600)
    const cols = await page.evaluate(() => {
      const grid = document.querySelector('[data-testid="comparison-player"] .grid')
      return grid ? getComputedStyle(grid).gridTemplateColumns.split(' ').length : 0
    })
    layouts[w] = { columns: cols, panes: (await videos(page)).length, overflow_px: await overflow(page) }
    await shot(page, `C2_fixture_comparison_${w}`)
  }
  expect(layouts[1440].columns === 3 && layouts[1024].columns === 2 && layouts[768].columns === 2 && layouts[390].columns === 1, `layouts ${JSON.stringify(layouts)}`)
  expect(layouts[1024].panes === 2, 'three panes kept at 1024 px')
  expect(Object.values(layouts).every((l) => l.overflow_px <= 1), `overflow ${JSON.stringify(layouts)}`)
  // keyboard: focus the player, space toggles playback, l steps +5 s
  await page.setViewportSize({ width: 1440, height: 900 })
  await setSeek(page, 20)
  await page.waitForTimeout(800)
  await page.getByRole('button', { name: /Play all/ }).focus()
  await page.keyboard.press('l')
  await page.waitForTimeout(1200)
  const k = await videos(page)
  expect(k.every((v) => Math.abs(v.t - 25) < 0.2), `keyboard step ${JSON.stringify(k.map((v) => v.t))}`)
  await context.close()
  return { sync, layouts }
})

let before = null
await step('A bind P1 to a roster player (dry run then explicit commit) → VERIFIED', async () => {
  const { context, page } = await newPage(browser)
  before = await identitiesState(page)
  await openIdentity(page, 1)
  await runOp(page, /Bind roster player/, async (d) => { await d.getByRole('combobox').selectOption({ label: 'Aarav Nair #10' }) })
  const after = await identitiesState(page)
  const p1 = after.find((i) => i.n === 1)
  expect(p1.state === 'VERIFIED' && p1.roster, `P1 ${JSON.stringify(p1)}`)
  expect(p1.cid === before.find((i) => i.n === 1).cid, 'P1 id changed by binding')
  await page.reload()
  await waitText(page, /Aarav Nair/, 60000)
  await shot(page, 'A_bound_roster')
  await context.close()
  return { p1 }
})

await step('H canonical output becomes STALE after the review; re-render is offered, never started', async () => {
  const { context, page } = await newPage(browser)
  await page.goto(`${FXU}/matches/${opsMatch}/videos`)
  const mode = page.locator('[data-testid="mode-CANONICAL"]')
  await mode.waitFor({ timeout: 120000 })
  expect(await mode.getAttribute('data-lifecycle') === 'STALE', `lifecycle ${await mode.getAttribute('data-lifecycle')}`)
  expect(await mode.locator('[data-status="STALE"]').count() === 1, 'old render not labelled stale')
  expect(await mode.getByRole('button', { name: /Re-render CANONICAL \(required\)/ }).count() === 1, 'no explicit re-render action')
  const jobs = await api(page, `${FXU}/api/matches/${opsMatch}/identity/jobs`)
  const renders = jobs.body.jobs.filter((j) => j.job_type === 'video_render')
  expect(renders.every((j) => j.terminal), 'a render was started automatically')
  await shot(page, 'H_canonical_stale')
  // I (again): explicit re-render → CURRENT, previous output kept as historical
  await mode.getByRole('button', { name: /Re-render CANONICAL/ }).click()
  await page.getByRole('dialog').getByRole('button', { name: 'Start render' }).click()
  await page.waitForFunction(() => document.querySelector('[data-testid="mode-CANONICAL"]')?.getAttribute('data-lifecycle') === 'CURRENT', null, { timeout: 600000, polling: 2000 })
  const statuses = await mode.locator('[data-status]').evaluateAll((els) => els.map((e) => e.getAttribute('data-status')))
  expect(statuses.includes('CURRENT') && statuses.includes('STALE'), `outputs ${statuses}`)
  await shot(page, 'I2_canonical_rerendered')
  await context.close()
  return { canonical_outputs: statuses }
})

await step('B merge P1 + P2 (compatible) keeps P1; C merge with P3 refused (cannot-link)', async () => {
  const { context, page } = await newPage(browser)
  await openIdentity(page, 1)
  await runOp(page, /^Merge$/, async (d) => { await d.getByRole('combobox').selectOption({ label: 'P2 · PROVISIONAL' }) })
  let s = await identitiesState(page)
  const p1 = s.find((i) => i.n === 1)
  expect(p1.members === 'trk_0104,trk_0218,trk_0250,trk_0300,trk_0320', `P1 after merge ${p1.members}`)
  expect(s.find((i) => i.n === 2).state !== 'PROVISIONAL', 'P2 still active after merge')
  await openIdentity(page, 1)
  const refused = await runOp(page, /^Merge$/, async (d) => { await d.getByRole('combobox').selectOption({ label: 'P3 · PROVISIONAL' }) }, { expectValid: false })
  const s2 = await identitiesState(page)
  expect(JSON.stringify(s2) === JSON.stringify(s), 'refused merge changed identities')
  await shot(page, 'C_merge_refused')
  await context.close()
  return { refusal: refused.match(/Dry run:[^\n]*|[A-Z_]*CONFLICT[^\n]*|CANNOT_LINK[^\n]*/)?.[0] || 'commit disabled' }
})

await step('D split P1 (trk_0300, trk_0320 depart) keeps P1; E revoke P3 link', async () => {
  const { context, page } = await newPage(browser)
  await openIdentity(page, 1)
  await runOp(page, /^Split$/, async (d) => {
    await d.getByRole('checkbox', { name: /300/ }).check()
    await d.getByRole('checkbox', { name: /320/ }).check()
  })
  let s = await identitiesState(page)
  expect(s.find((i) => i.n === 1).members === 'trk_0104,trk_0218,trk_0250', 'P1 members after split')
  const newIds = s.filter((i) => !before.some((b) => b.n === i.n))
  await openIdentity(page, 3)
  await runOp(page, /^Revoke$/, async (d) => {
    const opts = await d.getByRole('combobox').locator('option').allInnerTexts()
    const pick = opts.find((o) => /link_tracklets/.test(o))
    await d.getByRole('combobox').selectOption({ label: pick })
  })
  s = await identitiesState(page)
  const p3 = s.find((i) => i.n === 3)
  expect(!p3 || p3.state === 'RETIRED' || p3.members !== 'trk_0400,trk_0420', `P3 after revoke ${JSON.stringify(p3)}`)
  await shot(page, 'DE_split_revoke')
  await context.close()
  return { identities: s.map((i) => `P${i.n}:${i.state}:${i.members}`), new_numbers: newIds.map((i) => i.n) }
})

await step('J identity IDs and numbers stable across refresh and backend restart', async () => {
  const { context, page } = await newPage(browser)
  const a = await identitiesState(page)
  await page.goto(`${FXU}/matches/${opsMatch}/identities`)
  await page.locator('[data-testid="identity-register"]').waitFor({ timeout: 120000 })
  const regBefore = await page.locator('[data-testid="identity-register"]').innerText()
  execFileSync('bash', [path.join(TOOLS, 'servers.sh'), 'stop', '8823'], { stdio: 'inherit' })
  execFileSync('bash', [path.join(TOOLS, 'servers.sh'), 'start', '8823', '4193', path.join(path.dirname(TOOLS), 'store_fixture'), 'fixture_restarted'], { stdio: 'inherit' })
  await page.reload()
  await page.locator('[data-testid="identity-register"]').waitFor({ timeout: 120000 })
  const regAfter = await page.locator('[data-testid="identity-register"]').innerText()
  const b = await identitiesState(page)
  expect(JSON.stringify(a) === JSON.stringify(b), 'identity state changed across restart')
  expect(regBefore === regAfter, 'register changed across restart')
  await context.close()
  return { identities: b.map((i) => `P${i.n}:${i.cid.slice(0, 12)}`) }
})

// ================================================================================== F recovery, G workflow retry
const REC = FIX.match_rec
await step('F recover a partially committed batch (synthetic fixture)', async () => {
  const { context, page } = await newPage(browser)
  await page.goto(`${FXU}/matches/${REC.match_id}/review?tab=group&job=${REC.job_id}&run=${REC.run_id}&group=${REC.group_id}`)
  await waitText(page, /Appearance timeline/, 120000)
  await page.evaluate(({ matchId, request }) => {
    localStorage.setItem('sportsalgo-pending-group-reviews', JSON.stringify([{ matchId, request, planId: 'rpl_fixture',
      proposalLabel: 'G001', createdAt: new Date().toISOString(), lastStatus: null, batchId: null }]))
    localStorage.setItem('sportsalgo-reviewer-name', request.reviewer)
  }, { matchId: REC.match_id, request: REC.pending_request })
  await page.reload()
  await waitText(page, /Pending submissions/, 60000)
  await page.getByRole('button', { name: /Retry exact submission/ }).click()
  await waitText(page, /Committed|Already committed/, 60000)
  const res = await api(page, `${FXU}/api/matches/${REC.match_id}/identity/review/batches/${REC.batch_id}`)
  expect(res.body.batch_status === 'COMMITTED' && res.body.operations[0].recovered_from_audit === true, `batch ${res.body.batch_status}`)
  await context.close()
  return { batch_status: res.body.batch_status }
})

const WF = FIX.match_wf
await step('G a genuinely failed workflow stage is shown and retried from the browser', async () => {
  const { context, page } = await newPage(browser)
  await page.goto(`${FXU}/matches/${WF.match_id}/processing`)
  // The UI offers identity profiles only; the RAW_TRACKING workflow is started through the same public API.
  const started = await page.evaluate(async ({ base, m, j }) => (await fetch(`${base}/api/matches/${m}/workflows`, { method: 'POST',
    headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ source_job_id: j, processing_profile: 'RAW_TRACKING', render: { enabled: true } }) })).json(),
  { base: FXU, m: WF.match_id, j: WF.job_id })
  await page.goto(`${FXU}/matches/${WF.match_id}/processing`)
  await waitText(page, /Automated identity workflow/, 60000)
  await waitText(page, /FAILED/, 300000)
  await waitText(page, /RENDERING_FAILED/, 60000)
  await shot(page, 'G_workflow_failed')
  // Operator remediation: the corrupted source file is restored (fixture keeps the valid synthetic original).
  fs.copyFileSync(path.join(path.dirname(TOOLS), 'wf_valid_video.mp4'), path.join(path.dirname(TOOLS), 'store_fixture', WF.video_rel))
  await page.getByRole('button', { name: /Retry from failed stage/ }).click()
  await waitText(page, /Retry submitted/, 60000)
  let wf = null
  for (let i = 0; i < 200; i += 1) {   // the backend status is authoritative; then the UI must show it after refresh
    wf = await api(page, `${FXU}/api/matches/${WF.match_id}/workflows/${started.workflow_id}`)
    if (['COMPLETED', 'FAILED'].includes(wf.body.status)) break
    await page.waitForTimeout(3000)
  }
  await page.reload()
  await waitText(page, /Automated identity workflow/, 60000)
  await waitText(page, /COMPLETED/, 120000)
  expect(wf.body.status === 'COMPLETED', `workflow ${wf.body.status}`)
  await shot(page, 'G_workflow_retried')
  await context.close()
  return { workflow_id: started.workflow_id, status: wf.body.status }
})

// ================================================================================== T33/T34 layouts and keyboard on the new pages
await step('L1 new pages at 1440/1024/768/390 px: no horizontal overflow, controls reachable', async () => {
  const pages = [
    ['analysis', `${NT4}/matches/${NT4_MATCH}/analysis?job=${NT4_JOB}&run=${NT4_RUN}`, '[data-testid="match-analytics"]'],
    ['identities', `${P7A}/matches/${NT4_MATCH}/identities`, '[data-testid="identity-register"]'],
    ['inspector', `${NT4}/matches/${NT4_MATCH}/inspect?job=${NT4_JOB}&tracklet=trk_0178`, '[data-testid="inspector-headline"]'],
    ['exports', `${NT4}/matches/${NT4_MATCH}/exports`, '[data-testid="export-datasets"]'],
    ['videos', `${FXU}/matches/${opsMatch}/videos`, '[data-testid="comparison-player"]'],
  ]
  const out = {}
  for (const w of [1440, 1024, 768, 390]) {
    const { context, page } = await newPage(browser, { width: w, height: 900 }, `w${w}`)
    for (const [name, url, sel] of pages) {
      await page.goto(url)
      await page.locator(sel).first().waitFor({ timeout: 180000 })
      await page.waitForTimeout(400)
      out[`${name}@${w}`] = await overflow(page)
      if (w === 390 || w === 1024) await shot(page, `L1_${name}_${w}`)
    }
    await context.close()
  }
  const bad = Object.entries(out).filter(([, v]) => v > 1)
  expect(!bad.length, `overflow ${JSON.stringify(bad)}`)
  // keyboard on the timeline: focus, zoom, pan, n seeks
  const { context, page } = await newPage(browser)
  await page.goto(`${P7A}/matches/${NT4_MATCH}/identities`)
  await page.locator('[data-testid="identity-register"]').waitFor({ timeout: 120000 })
  await page.getByRole('button', { name: 'P1', exact: true }).click()
  const tl = page.locator('svg[role="application"]')
  await tl.waitFor({ timeout: 120000 })
  await page.waitForFunction(() => (document.querySelector('figure video')?.readyState ?? 0) >= 1, null, { timeout: 120000 })
  await tl.focus()
  const range0 = await page.locator('svg[role="application"]').evaluate((el) => el.previousElementSibling?.innerText || '')
  await page.keyboard.press('+')
  await page.keyboard.press('ArrowRight')
  const range1 = await page.locator('svg[role="application"]').evaluate((el) => el.previousElementSibling?.innerText || '')
  await page.keyboard.press('0')
  await page.keyboard.press('n')
  await page.waitForTimeout(1500)
  const t = await page.evaluate(() => document.querySelector('figure video')?.currentTime ?? null)
  expect(range0 !== range1, 'keyboard zoom/pan did not change the visible range')
  expect(t !== null && Math.abs(t - 11.6) < 0.1, `keyboard next appearance ${t}`)
  await context.close()
  return { overflow: out, keyboard_seek: t }
})

// ================================================================================== T30 code splitting
await step('T30 route chunks load lazily and deep links never render a blank page', async () => {
  const { context, page } = await newPage(browser)
  const js = new Set()
  page.on('response', (r) => { if (r.url().endsWith('.js')) js.add(r.url().split('/').pop()) })
  await page.goto(`${NT4}/`)
  await page.locator('h1').first().waitFor({ timeout: 60000 })
  const initial = new Set(js)
  for (const route of ['identities', 'videos', 'evaluation', 'exports', `inspect?job=${NT4_JOB}&tracklet=trk_0001`]) {
    await page.goto(`${NT4}/matches/${NT4_MATCH}/${route}`)
    await page.locator('h1').first().waitFor({ timeout: 60000 })
    expect((await page.locator('h1').first().innerText()).trim().length > 0, `${route} blank`)
  }
  const lazy = [...js].filter((f) => !initial.has(f))
  expect(lazy.some((f) => /VideoOutputsPage/.test(f)) && lazy.some((f) => /EvaluationPage/.test(f)) && lazy.some((f) => /ExportsPage/.test(f)), `lazy chunks ${lazy}`)
  expect(![...initial].some((f) => /VideoOutputsPage|EvaluationPage|ExportsPage|ComparisonPlayer|MatchAnalyticsPanel/.test(f)), 'lazy modules in the initial load')
  await context.close()
  return { initial_js_files: initial.size, lazily_loaded: lazy.length }
})

await browser.close()
const summary = { passed: results.filter((r) => r.ok).length, failed: results.filter((r) => !r.ok).length, results, consoleErrors, timings }
fs.writeFileSync(path.join(OUT, 'e2e_results.json'), JSON.stringify(summary, null, 2))
console.log(`\n${summary.passed} passed, ${summary.failed} failed, ${consoleErrors.length} console errors`)
process.exit(summary.failed ? 1 : 0)

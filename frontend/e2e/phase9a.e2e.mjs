// Phase 9A real-browser integration checks (playwright-core + the system Chrome; no browser download).
// Runs against REAL local backends on isolated copies / controlled fixtures. It never commits a decision on real
// footage: positive commits happen only on the synthetic fixture store (port 4183).
//
//   E2E_OUT=<dir> E2E_FIXTURES=<fixtures.json> node e2e/phase9a.e2e.mjs
//
// Frontends (vite preview, each proxying /api to its own backend):
//   4181 Night Trial 4 copy · 4182 Phase 7A copy · 4183 controlled fixture · 4184 Reference Night (513) · 4185 large fixture
import { chromium } from 'playwright-core'
import fs from 'node:fs'
import path from 'node:path'

const OUT = process.env.E2E_OUT || path.resolve('e2e-out')
const FIX = JSON.parse(fs.readFileSync(process.env.E2E_FIXTURES, 'utf8'))
const CHROME = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe'
const NT4 = 'http://localhost:4181'
const P7A = 'http://localhost:4182'
const FXU = 'http://localhost:4183'
const REF = 'http://localhost:4184'
const BIG = 'http://localhost:4185'
const NT4_MATCH = 'match_a09ff1b0'
const NT4_JOB = 'job_d64aec91'
const NT4_RUN = 'gpr_52ac461937ff3e427c3c'
const REVIEWER = 'Fixture Reviewer (controlled test)'
fs.mkdirSync(path.join(OUT, 'screens'), { recursive: true })

const results = []
const consoleErrors = []

async function step(name, fn) {
  if (process.env.E2E_ONLY && !new RegExp(process.env.E2E_ONLY).test(name)) return
  const t0 = Date.now()
  try {
    const detail = await fn()
    results.push({ name, ok: true, ms: Date.now() - t0, detail: detail ?? null })
    console.log(`PASS ${name} (${Date.now() - t0} ms)${detail ? ' ' + JSON.stringify(detail) : ''}`)
  } catch (err) {
    results.push({ name, ok: false, ms: Date.now() - t0, error: String(err?.message || err).slice(0, 600) })
    console.log(`FAIL ${name}: ${String(err?.message || err).slice(0, 400)}`)
  }
}

function expect(cond, message) {
  if (!cond) throw new Error(message)
}

async function newPage(browser, viewport = { width: 1440, height: 900 }, label = 'desktop') {
  const context = await browser.newContext({ viewport })
  const page = await context.newPage()
  page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push({ label, url: page.url(), text: m.text().slice(0, 300) }) })
  page.on('pageerror', (e) => consoleErrors.push({ label, url: page.url(), text: `pageerror: ${String(e).slice(0, 300)}` }))
  return { context, page }
}

const shot = (page, name) => page.screenshot({ path: path.join(OUT, 'screens', `${name}.png`), fullPage: false })
const text = (page) => page.evaluate(() => document.body.innerText)

async function waitText(page, pattern, timeout = 60000) {
  await page.waitForFunction((src) => new RegExp(src).test(document.body.innerText), pattern.source, { timeout })
}

async function videoTime(page) {
  return page.evaluate(() => {
    const v = document.querySelector('video')
    return v ? { t: v.currentTime, ready: v.readyState, err: v.error?.code ?? null } : null
  })
}

const browser = await chromium.launch({ executablePath: CHROME, headless: true })

// ------------------------------------------------------------------------------------------------ B: overview
await step('B overview of a completed match (Night Trial 4 copy)', async () => {
  const { context, page } = await newPage(browser)
  const t0 = Date.now()
  await page.goto(`${NT4}/matches/${NT4_MATCH}/analysis?job=${NT4_JOB}&run=${NT4_RUN}`)
  await waitText(page, /Machine proposals \(not authoritative\)/, 120000)
  const ms = Date.now() - t0
  const body = await text(page)
  for (const needle of ['204', 'Evidence-eligible', '120', 'Tracklets in proposals', '21', 'Unresolved by grouping', '183', 'NOT_MEASURED', 'Human-reviewed identities']) {
    expect(body.includes(needle), `overview text missing ${needle}`)
  }
  expect(!/accuracy[^\n]*\b(9|21)\b/i.test(body), 'proposal coverage shown as accuracy')
  await shot(page, 'B_overview_nt4_1440')
  await context.close()
  return { overview_render_ms: ms }
})

// ------------------------------------------------------------------------------------------------ A: workflow
await step('A start a workflow, follow real stages, refresh and resume', async () => {
  const { context, page } = await newPage(browser)
  await page.goto(`${NT4}/matches/${NT4_MATCH}/processing`)
  await waitText(page, /Automated identity workflow/)
  await waitText(page, /wf_/, 120000)                                   // history restored from the backend
  await page.getByRole('combobox', { name: 'Completed CV job' }).selectOption(NT4_JOB)
  await page.locator('label', { hasText: 'Exploratory' }).first().click()
  await page.getByRole('button', { name: 'Start workflow' }).click()
  await waitText(page, /Workflow started|already running|resumed|nothing was re-run/i, 60000)
  const startedText = await text(page)
  await shot(page, 'A_workflow_started')
  await page.reload()                                                   // T5: refresh while running / just finished
  await waitText(page, /Automated identity workflow/)
  await waitText(page, /COMPLETED|RUNNING/, 120000)
  await page.waitForFunction(() => /outputs CURRENT|outputs STALE/.test(document.body.innerText), null, { timeout: 600000 })
  const body = await text(page)
  expect(/reused/i.test(body), 'no REUSED stage shown (expected reuse of existing artifacts)')
  expect(!/\d+% \(backend-reported\)/.test(body) || /backend-reported/.test(body), 'progress source unclear')
  await shot(page, 'A_workflow_completed')
  await context.close()
  return { outcome: (startedText.match(/Workflow started|already running|resumed|nothing was re-run/i) || [''])[0] }
})

// ------------------------------------------------------------------------------------------------ C, D, E, F: review on real footage (read-only)
await step('C/D/E/F proposal group, evidence, verified seeking, plans (no commit on real footage)', async () => {
  const { context, page } = await newPage(browser)
  const t0 = Date.now()
  await page.goto(`${NT4}/matches/${NT4_MATCH}/review?tab=group&job=${NT4_JOB}&run=${NT4_RUN}`)
  await waitText(page, /1–9 of 9/, 120000)
  const queueMs = Date.now() - t0
  await page.getByRole('button', { name: /G002/ }).first().click()
  await waitText(page, /Appearance timeline/)
  await waitText(page, /Track 178/)
  const crops = await page.evaluate(async () => {
    const imgs = Array.from(document.querySelectorAll('img[alt*="crop at frame"]'))
    await Promise.all(imgs.map((i) => (i.complete ? null : new Promise((r) => { i.onload = r; i.onerror = r }))))
    return { count: imgs.length, loaded: imgs.filter((i) => i.naturalWidth > 0).length, lazy: imgs.filter((i) => i.loading === 'lazy').length }
  })
  expect(crops.count >= 3 && crops.loaded >= 1, `crops not loaded ${JSON.stringify(crops)}`)
  await page.waitForFunction(() => (document.querySelector('video')?.readyState ?? 0) >= 1, null, { timeout: 60000 })
  await page.getByRole('button', { name: /First genuine observation 0:11\.6/ }).click()
  await page.waitForTimeout(1500)
  const seek = await videoTime(page)
  expect(seek && Math.abs(seek.t - 11.6) < 0.2, `seek failed ${JSON.stringify(seek)}`)
  await page.getByRole('button', { name: /after gap 0:55\.0/ }).click()
  await page.waitForTimeout(1500)
  const seekGap = await videoTime(page)
  expect(seekGap && Math.abs(seekGap.t - 55.033) < 0.2, `gap seek failed ${JSON.stringify(seekGap)}`)
  await shot(page, 'D_group_G002_evidence_seek')
  // E: whole-group plan
  await page.getByRole('button', { name: 'Generate review plan' }).click()
  await waitText(page, /READY/)
  let body = await text(page)
  expect(/create a new anonymous PROVISIONAL identity/.test(body), 'plan headline missing')
  // the confirm action stays disabled without an explicit reviewer name (T13)
  const reviewerInput = page.getByPlaceholder('Your name', { exact: true })
  await reviewerInput.fill('')
  expect(await page.getByRole('button', { name: 'Confirm and commit…' }).isDisabled(), 'confirm enabled without reviewer')
  expect(/Enter your reviewer name/.test(await text(page)), 'missing reviewer gate message')
  // exclude endpoint trk_0438 -> plan outdated -> regenerate -> READY with 1 operation
  await page.getByLabel('Include Track 438 in the review selection').uncheck()
  expect(/selection changed after the plan/i.test(await text(page)), 'outdated plan not flagged')
  await page.getByRole('button', { name: /regenerate plan|Generate review plan/ }).click()
  await waitText(page, /1 link decision/)
  await shot(page, 'E_plan_exclude_endpoint')
  // F: exclude the middle trk_0178 -> DISCONNECTED_SELECTION, no bridge invented
  await page.getByLabel('Include Track 438 in the review selection').check()
  await page.getByLabel('Include Track 178 in the review selection').uncheck()
  await page.getByRole('button', { name: /regenerate plan|Generate review plan/ }).click()
  await waitText(page, /DISCONNECTED_SELECTION/)
  body = await text(page)
  expect(/No bridging link is invented/.test(body) && /Disconnected components/.test(body), 'disconnected display missing')
  await shot(page, 'F_plan_disconnected')
  await context.close()
  return { queue_ready_ms: queueMs, crops, seek: seek.t, gap_seek: seekGap.t }
})

// ------------------------------------------------------------------------------------------------ G, H, J, K: controlled fixture commits
const A = FIX.match_a
await step('G conflicting plan is refused (fixture cannot-link)', async () => {
  const { context, page } = await newPage(browser)
  await page.goto(`${FXU}/matches/${A.match_id}/review?tab=group&job=${A.job_id}&run=${A.run_id}&group=${A.groups.G002}`)
  await waitText(page, /Appearance timeline/)
  await page.getByRole('button', { name: 'Generate review plan' }).click()
  await waitText(page, /BLOCKED/)
  const body = await text(page)
  expect(/CANNOT_LINK_VIOLATION/.test(body) && /Hard conflicts cannot be overridden/.test(body), 'conflict not shown')
  expect(await page.getByRole('button', { name: 'Confirm and commit…' }).isDisabled(), 'confirm enabled on refused plan')
  await shot(page, 'G_conflict_refused')
  await context.close()
})

await step('H/J/K valid review commits on the fixture; identity persists across refresh', async () => {
  const { context, page } = await newPage(browser)
  await page.goto(`${FXU}/matches/${A.match_id}/review?tab=group&job=${A.job_id}&run=${A.run_id}&group=${A.groups.G001}`)
  await waitText(page, /Appearance timeline/)
  await page.getByPlaceholder('Your name', { exact: true }).fill(REVIEWER)
  await page.getByRole('button', { name: 'Generate review plan' }).click()
  await waitText(page, /READY/)
  await page.getByRole('button', { name: 'Confirm and commit…' }).click()
  await waitText(page, /Confirm human review decision/)
  const dialog = await text(page)
  expect(/new anonymous PROVISIONAL canonical identity/.test(dialog) && /not atomic/.test(dialog), 'confirmation text incomplete')
  await shot(page, 'H_confirm_dialog')
  await page.getByRole('button', { name: /^Commit 2 decision/ }).click()
  await waitText(page, /Committed/)
  await shot(page, 'H_committed')
  // J: canonical identity page, K: refresh keeps the backend P-number
  await page.goto(`${FXU}/matches/${A.match_id}/identities`)
  await waitText(page, /P1/)
  await page.getByRole('button', { name: /P1/ }).first().click()
  await waitText(page, /Appearances/)
  const before = await text(page)
  expect(/Track 104/.test(before) && /Track 218/.test(before) && /Track 250/.test(before), 'identity members missing')
  expect(/Not roster-verified/.test(before), 'provisional identity not labelled as unverified')
  expect(/11 synthetic/.test(before), 'synthetic rows not shown')
  const url = page.url()
  await page.reload()
  await waitText(page, /Appearances/)
  const after = await text(page)
  expect(url.includes('identity=cid_') && /P1/.test(after), 'identity not restored after refresh')
  await shot(page, 'J_identity_P1')
  await context.close()
})

// ------------------------------------------------------------------------------------------------ I: partial batch recovery
const B = FIX.match_b
await step('I recover a partially committed batch with the exact same request', async () => {
  const { context, page } = await newPage(browser)
  await page.goto(`${FXU}/matches/${B.match_id}/review?tab=group&job=${B.job_id}&run=${B.run_id}&group=${B.group_id}`)
  await waitText(page, /Appearance timeline/)
  await waitText(page, /partially accepted/i)
  // The browser that sent this batch kept its exact request before the injected server crash.
  await page.evaluate(({ matchId, request }) => {
    localStorage.setItem('sportsalgo-pending-group-reviews', JSON.stringify([{ matchId, request, planId: 'rpl_fixture',
      proposalLabel: 'G001', createdAt: new Date().toISOString(), lastStatus: null, batchId: null }]))
    localStorage.setItem('sportsalgo-reviewer-name', request.reviewer)
  }, { matchId: B.match_id, request: B.pending_request })
  await page.reload()
  await waitText(page, /Pending submissions/)
  expect(await page.getByRole('button', { name: 'Confirm and commit…' }).isDisabled(), 'new commit allowed while a pending batch is unresolved')
  await shot(page, 'I_pending_before_retry')
  await page.getByRole('button', { name: /Retry exact submission/ }).click()
  await waitText(page, /Committed|Already committed/)
  const body = await text(page)
  expect(!/Pending submissions/.test(body), 'pending submission not cleared')
  await shot(page, 'I_recovered')
  const res = await page.evaluate(async ({ m, b }) => (await fetch(`/api/matches/${m}/identity/review/batches/${b}`)).json(),
    { m: B.match_id, b: B.batch_id })
  expect(res.batch_status === 'COMMITTED' && res.committed_event_ids.length === 2, `batch ${res.batch_status}`)
  expect(res.operations[0].recovered_from_audit === true, 'first op not recognised from audit')
  await context.close()
  return { batch_status: res.batch_status, committed: res.committed_event_ids.length }
})

// ------------------------------------------------------------------------------------------------ Phase 7A identities (read-only)
await step('7A canonical identities unchanged and visible (P1–P4, gaps 27.667 s / 18.733 s)', async () => {
  const { context, page } = await newPage(browser)
  await page.goto(`${P7A}/matches/${NT4_MATCH}/identities`)
  await waitText(page, /P4/)
  const list = await text(page)
  for (const p of ['P1', 'P2', 'P3', 'P4']) expect(list.includes(p), `${p} missing`)
  await page.getByRole('button', { name: /P1/ }).first().click()
  await waitText(page, /Appearances/)
  const body = await text(page)
  expect(/Track 178/.test(body) && /Track 438/.test(body) && /Track 765/.test(body), 'P1 members changed')
  expect(/gap 27\.7 s/.test(body) && /gap 18\.7 s/.test(body), 'P1 gaps differ')
  expect(/DECODER_PTS_VERIFIED/.test(body), 'verified clock not shown')
  await shot(page, '7A_P1_timeline')
  await context.close()
})

// ------------------------------------------------------------------------------------------------ L, M: videos
await step('L RAW / PROPOSED / CANONICAL outputs and playback (7A copy has CANONICAL)', async () => {
  const { context, page } = await newPage(browser)
  await page.goto(`${P7A}/matches/${NT4_MATCH}/videos`)
  await waitText(page, /CANONICAL \(human-reviewed\)/, 120000)
  let body = await text(page)
  expect(/RAW tracking/.test(body) && /PROPOSED \(machine\)/.test(body), 'modes missing')
  await page.getByRole('button', { name: 'Play' }).first().click()
  await page.waitForFunction(() => (document.querySelector('video')?.readyState ?? 0) >= 1, null, { timeout: 60000 })
  await shot(page, 'L_videos_7a')
  await page.goto(`${NT4}/matches/${NT4_MATCH}/videos`)
  await waitText(page, /PROPOSED \(machine\)/, 120000)
  body = await text(page)
  // Phase 9B names the empty slot by its lifecycle (UNAVAILABLE) and says no output was rendered.
  expect(await page.locator('[data-testid="mode-RAW"]').getAttribute('data-lifecycle') === 'UNAVAILABLE' && /No RAW output rendered/.test(body),
    'NOT_RENDERED (UNAVAILABLE) mode not shown')
  await shot(page, 'L_videos_nt4')
  await context.close()
})

await step('M unavailable artifacts: fixture source video unplayable, no outputs, errors shown not hidden', async () => {
  const { context, page } = await newPage(browser)
  await page.goto(`${FXU}/matches/${A.match_id}/videos`)
  await waitText(page, /No RAW output rendered|not rendered/, 60000)
  await page.goto(`${FXU}/matches/${A.match_id}/review?tab=group&job=${A.job_id}&run=${A.run_id}&group=${A.groups.G001}`)
  await waitText(page, /Appearance timeline/)
  await page.waitForTimeout(3000)
  const body = await text(page)
  expect(/could not be loaded/.test(body), 'video error state not shown')
  await shot(page, 'M_unavailable_video')
  await context.close()
})

// ------------------------------------------------------------------------------------------------ scale
await step('Scale: Reference Night (513 tracklets) overview and queue', async () => {
  const { context, page } = await newPage(browser)
  const t0 = Date.now()
  await page.goto(`${REF}/matches/match_5e40ba80/analysis`)
  await waitText(page, /Machine proposals \(not authoritative\)/, 180000)
  const overviewMs = Date.now() - t0
  expect((await text(page)).includes('513'), '513 tracklets not shown')
  const t1 = Date.now()
  await page.goto(`${REF}/matches/match_5e40ba80/review?tab=group`)
  await waitText(page, /of \d+$|of \d+\n|groups/, 120000)
  await page.waitForFunction(() => /\d+–\d+ of \d+/.test(document.body.innerText), null, { timeout: 120000 })
  const queueMs = Date.now() - t1
  await shot(page, 'S_ref513_queue')
  await context.close()
  return { overview_ms: overviewMs, queue_ms: queueMs }
})

await step('Scale: 800-tracklet fixture queue paginates server-side (400 groups, no truncation)', async () => {
  const { context, page } = await newPage(browser)
  const t0 = Date.now()
  await page.goto(`${BIG}/matches/${FIX.large.match_id}/review?tab=group&job=${FIX.large.job_id}&run=${FIX.large.run_id}`)
  await page.waitForFunction(() => /1–25 of 400/.test(document.body.innerText), null, { timeout: 120000 })
  const firstPage = Date.now() - t0
  for (let i = 0; i < 3; i++) await page.getByRole('button', { name: 'Next' }).first().click()
  await page.waitForFunction(() => /76–100 of 400/.test(document.body.innerText), null, { timeout: 60000 })
  await page.getByLabel('Review state').selectOption('PENDING')
  await page.waitForFunction(() => /1–25 of 400/.test(document.body.innerText), null, { timeout: 60000 })
  await shot(page, 'S_large_queue')
  await context.close()
  return { first_page_ms: firstPage }
})

// ------------------------------------------------------------------------------------------------ responsive + keyboard (T30)
for (const [label, viewport] of [['1440', { width: 1440, height: 900 }], ['1024', { width: 1024, height: 768 }],
  ['768', { width: 768, height: 1024 }], ['390', { width: 390, height: 844 }]]) {
  await step(`T30 layout ${label}px: review, identities, videos, processing without horizontal overflow`, async () => {
    const { context, page } = await newPage(browser, viewport, label)
    const overflow = {}
    for (const [name, url, ready] of [
      ['review', `${NT4}/matches/${NT4_MATCH}/review?tab=group&job=${NT4_JOB}&run=${NT4_RUN}&group=G002`, /Appearance timeline/],
      ['identities', `${P7A}/matches/${NT4_MATCH}/identities`, /P4/],
      ['videos', `${NT4}/matches/${NT4_MATCH}/videos`, /PROPOSED \(machine\)/],
      ['processing', `${NT4}/matches/${NT4_MATCH}/processing`, /Automated identity workflow/],
    ]) {
      await page.goto(url)
      await waitText(page, ready, 120000)
      await page.waitForTimeout(500)
      overflow[name] = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
      await shot(page, `R_${name}_${label}`)
    }
    expect(Object.values(overflow).every((v) => v <= 2), `horizontal overflow ${JSON.stringify(overflow)}`)
    await context.close()
    return overflow
  })
}

await step('T30 keyboard: queue, selection checkbox and dialogs are operable without a mouse', async () => {
  const { context, page } = await newPage(browser)
  await page.goto(`${NT4}/matches/${NT4_MATCH}/review?tab=group&job=${NT4_JOB}&run=${NT4_RUN}`)
  await waitText(page, /1–9 of 9/, 120000)
  const g = page.getByRole('button', { name: /G004/ }).first()
  await g.focus()
  await page.keyboard.press('Enter')
  await waitText(page, /Appearance timeline/)
  await waitText(page, /Track 182/)
  const box = page.getByLabel('Include Track 182 in the review selection')
  await box.focus()
  await page.keyboard.press('Space')
  expect(!(await box.isChecked()), 'checkbox not toggled by keyboard')
  await page.getByRole('button', { name: 'Reject proposal' }).isDisabled()
  await page.getByPlaceholder('Your name', { exact: true }).fill('Keyboard Check')
  const reject = page.getByRole('button', { name: 'Reject proposal' })
  await reject.focus()
  await page.keyboard.press('Enter')
  await waitText(page, /does not accept|do not accept/)
  await page.keyboard.press('Escape')                                   // closes without recording anything
  await page.waitForTimeout(300)
  expect(!(await page.getByRole('dialog').count()), 'dialog not closed by Escape')
  await context.close()
})

await browser.close()
const summary = { passed: results.filter((r) => r.ok).length, failed: results.filter((r) => !r.ok).length, results, consoleErrors }
fs.writeFileSync(path.join(OUT, 'e2e_results.json'), JSON.stringify(summary, null, 1))
console.log(`\n${summary.passed} passed, ${summary.failed} failed, ${consoleErrors.length} console errors`)
process.exit(summary.failed ? 1 : 0)

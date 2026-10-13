# SESSION_HANDOFF.md — SportsAlgo ReID build · **READ THIS FIRST**

> Master resume-point for the appearance/ReID workstream on branch `reid`.
>
> ## ⚠️ CURRENT (2026-07-20, session 34, Claude Code) — READ `docs/data/changes/2026-07-20_session34_HANDOFF_purity_metric_and_levers.md` FIRST. Sections §1–§9 below are STALE (session 22–33) and are history, not current state.
> - **The PURITY METRIC now EXISTS** (it did not before) and is owner-labelled on **2 clips**:
>   test1 **1/15** switches (93.3% pure), test2 **2/14** (85.7% pure). `scripts/pod_purity.py` + `pod_purity_score.py`.
> - **§9.1 Stage-5c splitter WORKS** — fixed **3/3** owner-confirmed switches across both clips (recall 1.00),
>   `dup=0`, core-frag unchanged on test2, total tracks unchanged on test1. **0.80 is the measured sweet spot.**
>   👤 **OPEN DECISION: flip `STAGE5_SPLIT_ENABLED=True`?** (owner-gated; NOT done).
> - **§9.3 appearance-in-MATCH = INERT** (same-kit ⇒ no signal); **§9.4 birth gate = DUD** (frags worse; debris
>   re-emerges as orphans). Both built, default-OFF, byte-identical OFF.
> - **MERGING is SOLVED** — independently measured ~zero headroom (test1 1/6 marginal, test2 0/9).
> - **CORRECTION:** the "0.80 seam gate missed the swap" claim is a stage-9 DILUTION artefact — at the stage-5
>   tracklet level the swap is 0.789 (below the gate). The proposal to raise the gate to 0.85 is RETIRED.
> - **NO COMMITS. No default flipped.** Reproduction controls passed on both clips (recon_4071 == current config defaults).
>
> PREVIOUS (2026-07-14, session 33, Antigravity): §6/H3/H4 VALIDATED and ON by default.
> - **§6:** `TRACKER_MAX_AGE` reduced 60→20. GPU pod validation passed: frags/player = 4.071 (down from baseline 4.143) with 0 HARM. Shorter max_age cuts ghost coasting duration from 2.4s to 0.8s. Report: `docs/data/changes/2026-07-14_session33_s6_h4_gpu_validation.md`.
> - **H3:** Detector recall audit written (`docs/data/changes/2026-07-14_session33_H3_recall_audit.md`). Verdict: NMS non-binding; detector misses players; fix = pod R6/X2 re-run at conf~0.2.
> - **H4:** OC-SORT ORU validated + ON by default (`TRACKER_ORU_ENABLED=True` in `src/config.py`). GPU pod validation passed: frags/player = 4.071, 0 HARM, increases high-conf same-player recoveries from 1 to 3.
> Purpose: let a fresh chat resume WITHOUT re-reading every doc. Read this top-to-bottom,
> then open only the specific doc/section a task needs (via Filesystem MCP).

---

## 0. How to use this file + doc map

**Next chat, do this:**
1. Read this file fully — it is the current state + next steps + decisions.
2. Open canonical docs ON DEMAND (Filesystem MCP, `D:\SportsAlgo\workspace\football_vision\docs\`), only the section a task needs — do NOT read them all:
   - `REID_BUILD_SPEC.md` — implementable specs §1–§8. Open the section you implement.
   - `REID_BUILD_LOG.md` — decisions + rationale + checkpoint (the "why").
   - `FINDINGS_AND_DECISIONS.md` — failure register, decision log, research landscape, Phase A + Phase B (§10).
   - `PIPELINE_STATE.md` — live code/config ground truth (what is actually wired).
   - `Primer_v2.md` — domain/conceptual primer.
   - `TOOL_ROUTING.md` — who owns what.
   - `04-decision-log.md` — append-only activity log. Read the **TAIL** (last 2–3 entries), not the whole thing.
3. **After ANY change:** append an entry to `04-decision-log.md` (always-on CLAUDE.md rule) AND update §1 + §3 + §5 of THIS file. That is the maintenance contract — this file is only useful if it stays current.

**Tool routing:** chat = decisions/specs (writes docs only) · Claude Code = implement (src/ + config) · Antigravity = verify/measure. Flow: decide → implement → verify.

---

## 1. CURRENT STATE (session 22, 2026-06-26)

| Item | Status |
|---|---|
| 9-stage tracker | live, **motion-only** |
| §1 Stage 2b (ReID embedding producer) | ✅ **IMPLEMENTED + VALIDATED** — PRTreID 1-part/256-d; 16,176 rows; 82.95% valid; no VRAM leak. Gated `REID_EMBED_ENABLED` (off). |
| §8 src_det_idx join-fix | ✅ **IMPLEMENTED (Claude Code, session 19) + ACCEPTED (Antigravity)** — additive `src_det_idx` i64 threaded Stage 3→9; synthetic rows `-1`; loud-fail backstop in Stage 9. `box_source=="original"` rows key-join `(frame_id, src_det_idx)→stage_2b` at **100.00%** (17,991/17,991). 0 original rows lost their index. Tracking counts unchanged. |
| §7 loud-GMC | ✅ **IMPLEMENTED (Claude Code, session 19) + smoke-passed** — 4 affine-fail paths → WARNING with distinct `reason=` + running consecutive-failure count; benign startup stays DEBUG; dead WIP (`_fail_streak`/`_frame_counter`) wired in, not removed. GMC math byte-identical. `scripts/s7_smoke_gmc.py` 3/3. |
| §5 negative-graph | ✅ **PRIMITIVE RESTORED + config + smoke (Claude Code, session 20).** `tracker/neg_graph.py` restored verbatim from write-off §5; config `NEG_GRAPH_ENABLED` (False) + `NEG_GRAPH_MIN_OVERLAP` (3) added; `scripts/s5_smoke_neg_graph.py` 5/5 PASS (edges `[(1,2),(2,4)]`). **FIRST CONSUMER WIRED (§4a, session 22):** the AFLink `score_pair` veto now consumes it (default-off byte-identical). §3 re-acq still pending. Stage-5 untouched. |
| §4a neg-graph veto | ✅ **BUILT (Claude Code, session 22)** — veto in `postprocess/aflink.py::_find_candidates` (the `score_pair` caller); graph built from Stage-6 input before relabel; gated `NEG_GRAPH_ENABLED` (off → byte-identical); loud vetoes; `n_vetoed` in stats. Smoke `s6_smoke_neg_graph_veto.py` 4/4. Commits `e58d757`+`b55028e`. **Structural no-op under geometric scorer** (`n_vetoed`≡0; goes live with §4b). Antigravity verify pending. |
| §3–§9 specs | ✅ structural specs in `REID_BUILD_SPEC.md`. **§1+§7+§8 implemented; §5 primitive done; §4a veto built; B2 baseline measured.** Next build = §4b (gated §9) / §3 / §9. |
| §9 5-part model | ⛔👤 **Route 1 SELECTED** (PRTreID native parts_num=5 on SoccerNet-GSR/Tracking). 1-part blocker CONFIRMED from checkpoint config (`parts_num=1`, `parts_names=['id']`, `test_embeddings=['globl']`). Needs OWNER-authorized RunPod run. Interim BPBReID Occluded-Duke probe PROPOSED (FINDINGS §13). |
| Phase A (motion measurements) | ✅ complete |
| Phase B (appearance separability) | ✅ complete — **verdicts in §2; they re-plan the appearance work** |
| Consumer (anything reading embeddings) | ❌ none wired |

Nothing in the live pipeline consumes embeddings yet. Stage 2b runs only when `REID_EMBED_ENABLED=1` (must be `export`ed — there is **no dotenv loader**).

---

## 2. PHASE B RESULTS — decisive new evidence

Source: `data/experiments/run 24-06-2026/phase_b_measurements/` (+ FINDINGS §10).

- **B1 — mid-track swaps: NONE → do NOT build any in-tracker swap mechanism.** Embeddings are stable within tracks (median consecutive cosine 0.968, p5 0.904; n=95 tracks / 11k pairs). The 2 sub-0.70 blips are isolated noise. **High confidence.** ⇒ §3 contention-arbitration is **CUT** (not merely demoted).
- **B2 — re-acquisition: WEAK and UNDER-MEASURED.** True-pair mean cosine 0.776 vs random 0.734 — directionally positive, heavily overlapping. Suggested floor ~0.75 as a **tiebreaker/penalty, NOT a gate**; motion stays dominant. **BUT only 2/31 fragmentation events had both predecessor+successor embeddings** — the IoU embed→track join is too lossy. **Low confidence; the binding constraint is the join, not the embedding.**
- **B3 — contested pairs: keep contention-arbitration demoted.** Appearance correct 6/8 but margins ~0.01–0.03 cosine (inside the ~0.03 frame-to-frame noise band). n=8, single episode. **Medium confidence.**

**Two blockers before any §4 appearance decision can be trusted:**
1. **Lossy embed→track join (BLOCKING for §4/§3).** Embeddings are keyed `(frame_id, det_idx)`; track rows carry **no `det_idx`**, so the join is IoU-based → drops ~17% of embeddings and 29/31 B2 events. **Fix: propagate `det_idx` through Stage 3/4** (carry the source detection index onto each track row) — eliminates the join — OR embed Stage 5 boxes directly. This is **§8** in the spec. Until fixed, B2 cannot be measured properly.
2. **Clip representativeness — RESOLVED (owner-confirmed, session 18): `test_1.mp4` is CASUAL clothing** (the real deployment domain), not same-kit. So the weak B2 is NOT a same-kit artifact — it's either the broken join (n=2; most likely) or a real 1-part limit, which `§8` + the baseline B2 will disambiguate. Casual clothing is favourable for full-body separation, so the post-§8 1-part baseline may surprise upward; it also makes §9 Route 3 (own-footage pseudo-labels) cleaner.

**Net: appearance is unproven, not disproven. Don't kill it; don't build §4 on it yet. Fix the measurement first.**

**OWNER DIRECTION (session 18):** upgrade to a **5-part sports ReID model** (the shipped model is 1-part) — see `REID_BUILD_SPEC.md §9`. No released 5-part sports checkpoint exists → it requires TRAINING (relaxes the inference-only lock). Reconciliation that removes the conflict: **§8 (join fix) is the eval prerequisite for ANY model**, so it stays step 1; the 5-part training runs in parallel and must BEAT the 1-part baseline on the post-§8 B2 to ship.

---

## 3. NEXT STEPS (in order)

**STEP 1 — §8 det_idx join-fix — ✅ DONE + Antigravity-ACCEPTED.** Additive `src_det_idx` i64 threaded NMS→Stage 3/4→…→Stage 9; synthetic rows `-1`. **Canonical result: 100.00% key-join** on `run 24-06-2026` (17,991/17,991 `box_source=="original"` rows), 0 original rows lost their index, tracking counts unchanged, IoU spot-check median 0.8756. Spec `REID_BUILD_SPEC.md §8`. (The earlier 99.02% smoke was on the non-canonical `exp_t1000_1088` cache; the canonical 100% supersedes it.)

**PARALLEL (appearance-independent, anytime):**
- **§7 loud-GMC** — ✅ **DONE (Claude Code, session 19).** 4 affine-fail returns → WARNING + distinct reason + running consecutive-failure count; benign startup stays DEBUG; WIP wired in. GMC math byte-identical; `scripts/s7_smoke_gmc.py` 3/3. Spec §7.
- **§5 negative-graph** — ✅ **CONSUMER DECIDED: Option A (chat, session 20).** Neg-graph is consumed at **§3 (in-tracker re-acq) + §4 (AFLink stitch) only**; **Stage-5 stays motion-only** (the spec's Stage-5 wiring was a category error — fwd×bwd merge unites two views of the SAME player that fully overlap in time, so a >3-frame exclusion edge forbids correct merges). Decision + evidence in `FINDINGS_AND_DECISIONS.md §11`; spec §5 reconciled. **Hand-back to Claude Code:** restore `tracker/neg_graph.py` VERBATIM from `docs/REID_S5_NEG_GRAPH_WRITEOFF.md §5`, add `NEG_GRAPH_ENABLED` (bool, False) + `NEG_GRAPH_MIN_OVERLAP` (int, 3), wire ONLY the §4 `score_pair` veto when §4 is built (and §3 re-acq when it lands) — do NOT touch `stage_5_merge_tracks.py`. (Bonus when built: FREE hard negatives for §9 Route 3 training.)

**STEP 2 — baseline B2 + the 5-part model (NOW UNBLOCKED — §8 done):**
- **Real B2 on the 1-part model** (Antigravity) — ✅ **DONE**. The exact `(frame_id, src_det_idx)` join covered 29/35 (82.9%) candidate OCCLUSION/SPLIT events. True pairs mean=0.8618, Random pairs mean=0.8143. AUC=0.6606. Suggested floor: **0.92**. The separation is positive but weak, confirming the need for the 5-part model upgrade.
- **§9 — train the 5-part sports model** (owner-directed; chat scopes → training run). No released 5-part sports checkpoint → TRAIN. Route 1 (recommended): PRTreID native at `parts_num=5` on SoccerNet-GSR/Tracking. Route 2: BPBReID 5-part → fine-tune SoccerNet-ReID (340k thumbnails). Route 3 (best domain match, after 1/2): own footage via tracklet pseudo-labels + §5 neg-graph hard negatives. Spec `REID_BUILD_SPEC.md §9`. **The 5-part must beat the 1-part baseline (AUC > 0.66) on the post-§8 B2 or it doesn't ship.**
- **Clip representativeness — RESOLVED (session 18):** `test_1.mp4` is casual clothing = representative. Baseline B2 + any 5-part eval run on it directly (no need for a second clip on this account).

**STEP 3 — gated on Step 2's best model:**
- **§4a appearance-INDEPENDENT veto — ✅ BUILT (session 22, Claude Code):** §5 neg-graph veto wired into AFLink `score_pair` caller, model-free, default-off byte-identical, loud vetoes, Stage-5 untouched. Smoke 4/4. Antigravity verify pending. NOTE: structural no-op under the geometric scorer (`n_vetoed`≡0); goes live with §4b. See NEXT_STEPS.md #6 + 04-decision-log 2026-06-26T18:40.
- **§4b appearance AFLink + gallery** — with the chosen model's real B2 floor (`AFLINK_APP_SIM_FLOOR` ← measured; 0.92 is the 1-part baseline, NOT the ship floor). If appearance stays weak even at 5-part on a representative clip → §4b reduces to face-gallery-only reentry.
- **§3 in-tracker** — ✅ **IMPLEMENTED + GPU-VALIDATED (session 33, Antigravity).** Veto floor derived at **0.75** (`REID_INTRACK_VETO_ENABLED=True`). Fully assembled stack (with Part-A fallback, WS-merge, and Lever-2 gating) validated on GPU: 10.8% fragment reduction (81→58 testable tracks), **0 HARM**. Report: `docs/data/changes/2026-07-14_session33_reassembly_gpu_validation.md`.
- **§6 max_age** — ✅ **IMPLEMENTED + GPU-VALIDATED (session 33, Antigravity).** `TRACKER_MAX_AGE` 60→20. GPU pod validation passed: testable tracks = 57 (fragment rate 4.071 vs baseline 4.143) with 0 HARM. Cuts ghost duration by 3× (from 2.4s to 0.8s), cleaning Stage 5 merge. Report: `docs/data/changes/2026-07-14_session33_s6_h4_gpu_validation.md`.

---

## 4. DECISIONS LOCKED (don't relitigate without new evidence)
- Keep BoostTrack++ (motion is fine; appearance is the open question). Two appearance injection points only (Stage 3/4 cost; AFLink). Stage-5 merge stays motion-only.
- ReID model: currently PRTreID SoccerNet baseline **1-part / 256-d** (inference-only). **OWNER-DIRECTED UPGRADE (session 18): move to a 5-part sports model (§9)** — no 5-part sports checkpoint is published, so this requires TRAINING (relaxes the inference-only lock). §8 is the shared eval prerequisite; the 5-part must beat the 1-part baseline to ship.
- Embedding = standalone Stage 2b producer (loaded once, freed before concurrent Stage 3/4).
- Gating discipline: motion proposes, appearance only disambiguates, never frame-global, never overrides confident motion.
- Homography parked (separate branch). GMC robust. No team-color grouping. 40GB VRAM ceiling. Config-driven, loud failure.
- **NEW (Phase B): no in-tracker swap mechanism (B1); contention-arbitration cut (B1/B3); appearance re-acq is a weak tiebreaker pending a real B2 (B2); the embed→track join (§8) must be fixed before §4.**
- **NEW (session 25):**
  - **Invariant (a):** `reid` and `homography` stay isolated + independently hardened; neither merges into the other; the future **fusion** branch is a THIRD CONSUMER. Old "never merge homography into reid" stays literally true. One scope = one branch.
  - **Appearance is NOT a within-team identity signal — permanent, not pending §9.** Session 24: same-jersey teammates at chance across 1/5/8-part (AUC 0.43–0.50, 84/84 overlap). Within-team ID is jersey-number OCR, not embeddings; the pipeline stays motion-dominant for within-team. §9's ship-bar now INCLUDES same-jersey separation (predicted to fail).
  - **BPBReID-OccludedDuke is a CONFIRMED ReID backend** for the distinct-appearance / casual domain (session 23 clean-label: 5/8-part separate distinct-build same-kit players AUC 1.0 where 1-part overlaps). It is used for ReID. Its scope boundary = NOT same-jersey teammates. Retires the "§13 probe / vague" framing.
  - **World-coordinate association is the PRIMARY universal fragmentation lever** (~50% ID-switch ↓ appearance-free in the literature) — pursued via the homography workstream (P2) and consumed in fusion (P3). Reframes homography from "stats-only" to "top association fix."
  - **No AFLink/GSI → GTA replacement** (CORRECTION): AFLink is the Connector; GSI is Stage-8 smoothing; neither is swapped for GTA. The additive GTA idea is a **Splitter** AFLink lacks (motion/world-coord metric, P3).

---

## 5. PENDING DOC EDITS (status: APPLIED 2026-06-24 unless noted)
- `FINDINGS_AND_DECISIONS.md` §10 Phase B — ✅ applied.
- `REID_BUILD_SPEC.md` §3/§4 Phase-B reconciliation + new §8 — ✅ applied.
- `REID_BUILD_LOG.md` checkpoint refresh — ✅ applied.
- `04-decision-log.md` session-17 entry — ✅ applied.
- `Primer_v2.md` casual-clothing-vs-same-kit reconciliation — ⏳ deferred until clip representativeness (step 4) is resolved.
- **§8 (session 19, Claude Code):** `PIPELINE_STATE.md` §C (src_det_idx + box_source correction), this file §1/§3, `04-decision-log.md` session-19 entry — ✅ applied.
- **§7 + §5 (session 19, Claude Code):** this file §1/§3/§5, `04-decision-log.md` §5+§7 entry, `docs/REID_S5_NEG_GRAPH_WRITEOFF.md` (created) — ✅ applied.
- **§5 consumer decision (session 20, chat):** Option A recorded in `FINDINGS_AND_DECISIONS.md §11` + `04-decision-log.md` session-20 entry; `REID_BUILD_SPEC.md §5` reconciled (Stage-5 wiring retired, consumer = §3/§4); this file §1/§3/§5 updated. ✅ applied. **OPEN owner action CLEARED.** Next: Claude Code restores the primitive + wires §4 (per §3 hand-back).
- **§5 primitive restore (session 20, Claude Code):** `tracker/neg_graph.py` restored verbatim from write-off §5; `config.py` `NEG_GRAPH_ENABLED`/`NEG_GRAPH_MIN_OVERLAP` added; `scripts/s5_smoke_neg_graph.py` created (5/5 PASS); this file §1/§5, `PIPELINE_STATE.md §B`, `04-decision-log.md` session-20 entry — ✅ applied. **DORMANT — no consumer; the §4 build wires the `score_pair` veto.**
- **§4a neg-graph veto (session 22, Claude Code):** veto wired into `postprocess/aflink.py::_find_candidates` (the `score_pair` caller, NOT `stage_6_aflink.py` — that file is pure orchestration); graph built from Stage-6 input before relabel; `stage_6_aflink.py` threads the 2 config keys; `scripts/s6_smoke_neg_graph_veto.py` created (4/4 PASS); this file §1/§3/§5, `NEXT_STEPS.md #6`, `04-decision-log.md` 2026-06-26T18:40 entry — ✅ applied. Src commits `e58d757`+`b55028e` (docs left uncommitted, owner scoped commits to `src/`). `neg_graph.py` unchanged; `stage_5` untouched. **Structural no-op under geometric scorer; goes live with §4b. Antigravity verify pending.**

---

## 6. GOTCHAS / WATCH OUT FOR
- No dotenv loader → `export REID_EMBED_ENABLED=1` (placing it in `.env` does nothing).
- `pip install prtreid` replaces CUDA torch with a CPU wheel + pulls GUI opencv → use `scripts/setup_reid_weights.py --no-deps`; reinstall base-image torch (`2.2.0+cu121`).
- Windows only: `import torch` must precede `import pandas` (c10.dll, WinError 1114).
- Weights: Zenodo 10653453 (PRTreID, MD5 9633…650e) + 10604211 (HRNet, MD5 58ea…9721) → `models/reid/`. Inputs/weights move dev↔pod via S3 (`scripts/pod_inputs_s3.py`), not git.
- `data/changes/2026-06-23_session16_stage2b.md` deferred edits were APPLIED by Antigravity → move it to `data/changes/applied/`.
- `200001+` track IDs = Stage-5 backward-pass orphans (`ORPHAN_ID_START`), NOT chunk artifacts. Their Kalman-shifted boxes also break the IoU embed join.
- `TRACKER_N_CHUNKS=1` (no chunking) for accuracy runs; chunking fragments identity, untested for N>1.

---

## 7. CODEBASE MAP (compact)
- Entry: `python -m src.exp_det_track.run` · config `src/config.py` (all knobs; no `.env` tracker keys loaded → live = defaults).
- Stages `src/exp_det_track/`: `stage_1_detect.py` (YOLO26-L) → `stage_2_nms.py` → **`stage_2b_embed.py` (ReID producer, gated)** → `stage_3_track_forward.py` / `stage_4_track_backward.py` (BoostTrack++) → `stage_5_merge_tracks.py` (motion merge; mints 200001+ orphans) → `stage_6_aflink.py` (geometric stitch; `score_pair()` = §4 injection point) → `stage_7_backfill.py` → `stage_8_smooth.py` → `stage_9_emit.py`.
- Tracker `src/exp_det_track/tracker/`: `boosttrack.py` (Track/Detection/Kalman/max_age), `matching.py` (HMIoU+Soft-BIoU cost, cascade — §3 injection point), `gmc.py` (ORB-GMC — §7), `kalman_filter.py`.
- ReID weights `models/reid/`. Embeddings out: `data/experiments/<exp>/pipeline/stage_2b_embeddings.parquet` keyed `(frame_id, det_idx)`.
- Measurement scripts `src/exp_det_track/`: `measure_phase_a.py`, `measure_phase_b.py`, `analyze_track_splits.py`, `render_overlay.py`.

---

## 8. PHASE-1 HARDENING CHECKLIST (NEW, session 25)

Project entered a **3-phase restructure**: **P1 harden `reid`** → P2 homography fixes (separate
branch/scope) → P3 new **fusion** branch. Current phase = **P1**. Invariant (a): `reid` and
`homography` stay isolated and independently hardened; neither merges into the other; fusion is a
third consumer. "As hardened as possible" for `reid` means closing these before fusion work begins:

1. **H1 — §4a Antigravity-verify.** §4a (neg-graph veto in AFLink) is built + smoke 4/4 but the
   Antigravity verify is still open. Close it. Structural no-op under the geometric scorer
   (`n_vetoed≡0`) — it goes live with the §4b appearance term.
2. **H2 — orphan-count audit.** The fwd/bwd two-pass + Stage-5 merge leaves 200001+ backward-pass
   orphans UNMERGED, and the count is reportedly high — a real ID-churn driver, not just a namespace
   artifact. Quantify by grep before any claim (no invented number). FINDINGS §15.
3. **H3 — detector small-object recall audit. ✅ DONE (session 33).** Audit report written:
   `docs/data/changes/2026-07-14_session33_H3_recall_audit.md`. Verdict: NMS non-binding (0 rows
   dropped S1→S2); detector itself misses players (min 3/14 per frame, 27% tracks >25% miss rate,
   17.3% dets <96px). Fix = pod R6/X2 re-run at conf~0.2 (separate dispatch, requires pod).
4. **H4 — motion-only re-acq (OC-SORT ORU + shorter max_age). ✅ VALIDATED + ON (default) (session 33).**
   ORU implemented in `boosttrack.py` and activated by default (`TRACKER_ORU_ENABLED=True` in `src/config.py`). GPU pod validation passed: testable tracks = 57 (fragment rate 4.071) with 0 HARM. ORU corrects velocity drift over coasting gaps, increasing high-conf SAME multicut recoveries from 1 to 3. Report: `docs/data/changes/2026-07-14_session33_s6_h4_gpu_validation.md`.
5. **§4a/§9/jersey tracks** continue per the existing stack — hardening does not pause them.

The ordered tracker for all of this is `docs/NEXT_STEPS.md` (P1-HARDENING + P3-FUSION rows).

---

## 9. SESSION-26 STRATEGIC REVIEW (2026-07-02) — what changed since the grids above

Full study: `docs/data/changes/2026-07-02_session26_strategic_review.md` · canonical WHY: `FINDINGS_AND_DECISIONS.md §17` · new work rows: `NEXT_STEPS.md` SESSION-26 table (R1–R8, LG1, Q1–Q3).

- **Verdict (b):** architecture sound; NO major change before the evidence gates (C1 CAMELTrack test, zoom↔pano bridge experiment, #8 retrain) report.
- **Since the §1–§3 grids (session-22-era):** §4a verified; §13 probe done; session-24 jersey wall (same-jersey at chance — stands); session-25 owner eval (arm-E 92% casual / geometric 18%); W1 arm-E §4b consumer WIRED default-OFF (commit `2e416a8`, floor 0.9186 derived); H2 orphan audit (~15% of final ids, `overlap_below_ratio` ~60% / `iou_below_thresh` ~25%); H3 recall audit (small-track gaps 4×; conf-floor unmeasurable read-only).
- **[session 29, 2026-07-10] #8 ship gate RE-BASED AGAIN + FORMALIZED:** the session-26 ">92% beat-arm-E AND AUC>0.937" bar was un-passable (bar above arm-E's own 91.8%; arm-E non-shippable) → RETIRED. New criterion (named constants in `scripts/probe_bpbreid/ship_gate_verdict.py`): G-A AUC≥0.95 AND G-B acc≥90% (floor) AND G-C copresent-AUC≥0.97/no-HARM-regression. swin6 → SHIPS-ELIGIBLE (0.9645/91.7%/0.99), occ-duke arm-E → NOT (G-A 0.937<0.95). Owner ratifies the 3 thresholds. FINDINGS §32; study `2026-07-10_session29_shipgate_rebase.md`.
- **Key session-26 corrections:** Stage-5 gate dominates ORPHANS only, not fragmentation overall; #8 ship gate rebased to the owner-label harness; C1-gate CLOSED for the test (repo-B D014, Apache 2.0); the `…CAMELTRACK_test_handoff.md` file never existed (content = `…handoff_chat_next.md §C`).
- **Key new propositions:** R1 stabilized-coordinate AFLink (composed GMC affines — parallax-free crop makes this near-exact); R2 appearance-led connector for CASUAL (owner-gated — amends "appearance never proposes" on new evidence); R4 Stage-5b tracklet-sampled embeddings (owner-gated — ~10–50× cheaper); R5 forward-only ablation (settles one-pass-vs-two-pass with data); R7 exemplar-set metric.
- **LG1 (blocking):** arm-E production-ON forbidden until the #8 retrain replaces the CC BY-NC-SA occ-duke checkpoint. The retrain is the license unblock.
- **Stage-5 call:** no surgery, no appearance term — the connector owns re-acquisition; make AFLink competent (R1/R2) instead.

---

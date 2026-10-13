# REID_BUILD_LOG.md — P0/P1 appearance build: decisions, suggestions, section status
> Running log for the reid-branch appearance build (Stage 2b embedding + gated fusion cost).
> Authored in chat (write-scoped to docs/ spec+log only); all src/ + config.py edits are Claude Code's.
> Pairs with FINDINGS_AND_DECISIONS.md (the "why"). Distinct from docs/session-logs/CHECKPOINT.md (general project checkpoint).
> Tags: DECISION·FINDING·CORRECTION·SUGGESTION·OPEN — Sev (blocking/high/med/low) — Pri P0/P1/P2/P3/Parked

---

## ▶ CURRENT CHECKPOINT — RESUME HERE  (updated 2026-06-24 · session 18)
> NOTE: `docs/SESSION_HANDOFF.md` is the master resume-point (read it first); this block is the LOG-specific checkpoint.
- **State:** branch `reid`. §1 Stage 2b IMPLEMENTED + VALIDATED (PRTreID primary, 1-part/256-d, 16,176 rows, 82.95% valid, no leak). Phase A + **Phase B COMPLETE**. §3–§8 structural specs written (REID_BUILD_SPEC.md); none implemented. Nothing consumes embeddings yet.
  - **Phase B verdicts:** B1 (high) NO mid-track swaps → in-tracker swap mechanism CUT. B2 (low, n=2) appearance is a WEAK re-acq tiebreaker (~0.75), and BLOCKED by a lossy IoU embed→track join (2/31 events) → fix via §8 (det_idx propagation). B3 (med) keep contention demoted. RESOLVED (session 18): clip is CASUAL clothing (representative) — retires the analyst's 'same-kit / weak-is-expected' framing; weak B2 is now join-artifact-or-real, §8 disambiguates.
  - **OWNER DIRECTION (session 18) — DECISION:** upgrade to a **5-part sports ReID model** (§9). RELAXES the inference-only lock; supersedes the prior "no 5-part now" decision. No released 5-part sports checkpoint exists → must TRAIN (Route 1: PRTreID native at parts_num=5 on SoccerNet-GSR/Tracking; Route 2: BPBReID 5-part → fine-tune SoccerNet-ReID 340k thumbnails; Route 3: own footage via tracklet pseudo-labels + §5 neg-graph hard negatives). **§8 is the shared eval prerequisite** (can't benchmark any model without the exact join); the real B2 on the 1-part model = the baseline the 5-part must beat. I flagged that Phase B pointed at the join (not the embedding) as the binding constraint — owner chose to set up 5-part regardless; §8-first keeps it evidence-gated since §8 is needed either way.
- **Locked:** Forks 1–3 + lifecycle fork; exactly TWO appearance injection points (Stage 3/4 cost + AFLink/gallery); PRTreID SoccerNet-baseline weights (Zenodo, inference-only — VERIFIED) primary, BPBReID fallback; REID_INPUT_H=384; §1 Stage 2b schema.
- **Lead work order (session 18):** §8 det_idx join-fix (eval prereq for ANY model) → [§7 loud-GMC + §5 neg-graph in parallel] → real B2 on 1-part (BASELINE) ∥ §9 train 5-part sports model → §4 AFLink (best model) → §3 minimal (contention CUT) → §6 max_age.
- **Immediate next action:** (1) §8 det_idx propagation FIRST (prereq to benchmark any model). (2) §7 + §5 in parallel (independent). (3) Antigravity runs real B2 on 1-part = baseline. (4) §9 train 5-part sports model (Route 1) — must beat baseline. (5) clip representativeness DONE (casual = representative). Do NOT ship the placeholder 0.75 floor; do NOT ship a 5-part model that doesn't beat baseline.
- **Pipeline-run policy:** the Stage-2b-integrated run is DONE (run 24-06-2026). Phase B now runs as an ANALYSIS on its parquets — no new pipeline run needed. A 2nd clip stays deferred to end-to-end validation.
- **Biggest corrections to remember:** (1) analyze_track_splits OCCLUSION = fragmentation, NOT mid-track swap — swaps are UNMEASURED until Phase B. (2) M4 "CHUNK_STITCH/GHOST" bucket = Stage-5 merge orphans (single-chunk run), NOT chunk artifacts. (3) contention-arbitration DEMOTED (geometry leaves <0.15% of decisions ambiguous, and swaps aren't near-ties so a contention gate can't catch them).
- **Open before finals:** §8 join-fix → real B2 (the binding constraint for §4); max_age value needs a gap-length histogram; single-clip end-to-end validation deferred. [Clip representativeness RESOLVED session 18: casual clothing = representative.]
- **Read order for a fresh instance:** `docs/SESSION_HANDOFF.md` → this block → log body → FINDINGS_AND_DECISIONS.md (§10 = Phase B) → REID_BUILD_SPEC.md.

---

## Locked forks
- DECISION (P0) — Fork 1: embedding = STANDALONE precompute (Stage 2b). Model loaded once and freed before the concurrent Stage 3/4 passes; no inline-in-tracker embedding (avoids 2x resident weights under CONCURRENT_TRACKER_PASSES).
- DECISION (P1) — Lifecycle fork: embedding FEEDS the lifecycle via a cached per-track visibility-weighted aggregate, used in the gated cost to re-acquire coasting tracks. max_age = boundary between live re-acquisition and AFLink/gallery reentry. NO separate appearance lifecycle controller.
- DECISION (P0) — Fork 2: gated cost form — see §3 (re-shaped post-Phase-A).
- DECISION — Fork 3: ONE shared negative-graph (> NEG_GRAPH_MIN_OVERLAP co-existence frames ⇒ mutual exclusion), hard infeasibility at both injection points.
- CONSTRAINT — exactly TWO appearance injection points: (1) Stage 3/4 cost, (2) AFLink scorer + gallery. Stage-5 merge stays motion-only; orphan stitching is handled by the appearance-AFLink (runs over the whole post-merge table), NOT by a third injection into merge.

## Phase A findings (exp_t1000_1088, 1500f / 94 tracks; measure_phase_a.py, instrument-only)
- FINDING (high) M1 — per-frame association almost never AMBIGUOUS: contention rate <0.15% across margin 0.02–0.30 (max 22/15,489 at m=0.30). BUT a mid-track swap is a confident-WRONG match (occluder wins cleanly, zero contention) → a contention gate structurally cannot catch the dominant swap mode. (M1 measured det-side contention; dominant mode has neither side ambiguous.)
- FINDING (high) M2 — geometry USELESS for re-acquisition: median cost_pred = 1.00 (stale Kalman box zero-overlap at reappear), median gap_cost negative. Validates fork-1 (blind-IoU re-acq impossible → appearance-gating mandatory). Gaps 37–84f mostly exceed max_age=60 ⇒ §4 AFLink/gallery events, not §3. n=17 after skips.
- FINDING (resolved) M3 — cold-start non-issue: median predecessor len 44f, median track-age-at-decision 129f. Only the p5–p25 tail (1–13f, short SPLIT predecessors) is at risk.
- CORRECTION (high) M4 — "CHUNK_STITCH/CHUNK_GHOST" (~11.7%) is NOT chunks. 100k namespace EMPTY in stage_5/9; 200k+ IDs minted only by ORPHAN_ID_START=200_001 (stage_5_merge_tracks.py:36) for backward tracks Stage-5 couldn't IoU-match forward (TRACK_ID_OFFSET=100_000 at stage_4:40, all absorbed by merge). Single-chunk run ⇒ fwd/bwd MERGE ORPHANS (under-matching at MERGE_IOU_THRESH=0.25), not chunk artifacts. Retire the "chunk" reading. Multi-chunk N>1 still UNTESTED.

## Re-prioritization (post-Phase-A) — DECISIONs
- DECISION (P0) — §4 appearance-augmented AFLink + face gallery is now the HIGHEST-confidence win: owns long-gap REENTRY (geometric AFLink fails for the same cost≈1.0 reason as M2) AND absorbs the 35 Stage-5 merge orphans (runs over the whole post-merge table). No new injection point.
- DECISION (P0→narrowed) — §3 in-tracker shrinks to: short-gap appearance-gated re-acquisition (motion HMIoU saturated ≈1.0, so the gate is part_sim ≥ floor within a LOOSE proximity+gap window, scope = gaps inside max_age) + maturity gate REID_APP_MIN_TRACK_AGE=10.
- DECISION (reserve, Phase-B-gated) — contention-arbitration DEMOTED: idle in M1 AND wrong-tool for swaps. Build only if Phase B shows swaps are both prevalent AND near-ties.
- DECISION — §5 merge stays motion-only (IoU); orphan absorption downstream via §4. MERGE_IOU_THRESH tuning = separate motion-side work.
- DECISION — 2nd-clip Phase-A re-measure DEFERRED: not run now. The worthwhile run is the Stage-2b-integrated one on the existing clip (→ Phase B); a fresh clip is reserved for end-to-end appearance validation + CAMEL bake-off later.
- NOTE — this inverts the original "P0a in-tracker first" lean (FINDINGS §6): data says post-hoc/global appearance (§4) is the higher-confidence win.

## Spec section status
- §1 Stage 2b embedding precompute — IMPLEMENTED + VALIDATED (2026-06-24, all 14 acceptance pass; PRTreID primary, num_parts=1/embed_dim=256, stretch transform, no leak). Full spec in REID_BUILD_SPEC.md.
- §4 AFLink scorer (fork 4) — PROMOTED to first appearance target after §1. Appearance + gallery; absorbs merge orphans; negative-graph veto applies.
- §3 in-tracker cost — RE-SHAPED (above), reduced scope, draft pending.
- §5 negative-graph global / §6 max_age value / §7 loud-GMC — PENDING.

## Config bounds (Phase A — bounds only; finals after Phase B)
- REID_APP_CONTEST_MARGIN: 0.04 .. 0.20 — but mode demoted.
- Re-acquisition gate: replace cost-floor (cost_pred≈1.0 useless) with part_sim floor + proximity/gap gate.
- REID_APP_MIN_TRACK_AGE: 10 frames (con-3 closed).

## Model decision
- CORRECTION (high, 2026-06-23, SUPERSEDES the earlier "no PRTreID weights" correction) — PRTreID weights DO exist inference-only. The SoccerNet-GSR baseline checkpoint is on Zenodo (`prtreid-soccernet-baseline.pth.tar`, record 10653453) + HRNet-W32 backbone (record 10604211), auto-downloaded by sn-gamestate/tracklab; verified loading in a live run log + the GSR paper. The prtreid REPO Releases tab being empty was a red herring — the weights live in the sn-gamestate ecosystem, not the prtreid repo. No training run needed.
- DECISION (RESOLVED, locked) — REID_BACKEND=prtreid PRIMARY (SoccerNet-trained, sports-domain, inference-only). BPBReID = fallback only. Load via the VlSomers/prtreid package (torchreid fork) or the sn-gamestate wrapper; role/team head layers are discarded on load (expected, ignored); extract per-part embedding + visibility. Bonus: the GSR baseline itself averages PRTreID embeddings per tracklet — same track-level aggregate as our fork-1 design.
- DECISION (unchanged) — identity head only; learnable part attention (no keypoint prompts); KPR-with-prompts gated behind a validated crop-level keypoint source. REID_INPUT_H=384.
- OPEN (Claude Code) — wire the prtreid model-load path (deps + 2 Zenodo downloads w/ MD5 verify; torch compat vs RunPod base image); read the prtreid test transform (pad-to-aspect vs stretch-to-384x128 + norm); set EMBED_DIM/NUM_PARTS from the loaded model.
- RESOLVED (2026-06-24 run) — load path wired; both Zenodo weights MD5-verified; PRTreID loaded inference-only as PRIMARY. Transform = stretch (direct resize 384x128, ImageNet norm).
- CORRECTION (med, affects §3/§4) — the SoccerNet PRTreID baseline is **num_parts=1, embed_dim=256** (single foreground-body embedding, gwap pooling, learnable_attention OFF) — NOT the 5-part decomposition assumed from generic BPBReID docs. Implication: §3/§4 'part-wise visibility-weighted similarity' collapses to single-vector cosine × one visibility scalar; occlusion-robustness rests on gwap foreground pooling, not part decomposition (an occluder can still partially contaminate the single pooled vector). Reinforces measuring mid-track swap prevalence in Phase B BEFORE building any in-tracker swap mechanism.
- DECISION (num_parts) — do NOT chase a 5-part PRTreID now. The PAPER architecture is 5 parts + foreground (f1..f5 + f_f); the RELEASED SoccerNet baseline CHECKPOINT is configured/trained 1-part (gwap foreground), verified via its embedded yacs config + state-dict shapes + clean no-mismatch load. A 5-part model would require GSR training (the Option-A cost we avoided) and no 5-part checkpoint is published. The 1-part foreground vector is robust at the TRACKLET-AGGREGATE level (§4 reentry / re-acq, where occlusion averages out); the 1-part limitation bites most for per-frame in-tracker OCCLUSION swaps — already demoted/Phase-B-gated. So: ship 1-part; revisit 5-part (training) ONLY if Phase B pins single-vector occlusion contamination as the bottleneck. Definitive check available: inspect checkpoint keys (pixel_classifier output channels, presence of a 5-part branch).

## Suggestions / reserves
- SUGGESTION (reserve, P2) — CAMELTrack (learned multi-cue association, Somers 2025; TrackingLaboratory/CAMELTrack). Cue-agnostic (no team-feature dependency), <1hr train, released weights incl. SportsMOT. NOT adopted: replaces BoostTrack++ + the §3/§4 work; trades explicit GMC/hard-neg-graph/debuggability for off-domain learned association. Plan: build §2b → A/B vs BoostTrack+++gated-appearance on a labeled clip → decide on HOTA/IDF1.
- CORRECTION — "learned association = no" (FINDINGS §8) retired AS APPLIED TO CAMELTrack.

## Prior change-log reconciliations (RUN_LOG_SESSION_15)
- FINDING — DETECT_BATCH_SIZE used as a cap on VRAM auto-batch (auto=16, cap=4, chosen=4). Resolves PIPELINE_STATE Unknown F.
- FINDING — GMC frame-read failure already loud; silent-DEBUG returns are the affine-estimation paths in gmc.py. Loud-GMC (P2) targets those.

## Open / next
- OPEN — Phase B (needs Stage 2b): mid-track swap prevalence via intra-track embedding discontinuity (decides whether ANY in-tracker swap mechanism is built); appearance separability on contested pairs; final part_sim floor / λ.
- OPEN (deferred, not blocking) — single-clip caveat (M2 n=17); confirm on a fresh clip during end-to-end validation, not now.
- OPEN — max_age value (§6): derive from gap-length histogram, not chosen.
- OPEN — multi-chunk N>1 merge fragmentation: untested.
- NEXT — write §1 to REID_BUILD_SPEC.md → Claude Code starts Stage 2b → Stage-2b-integrated run → Phase B → then §4 AFLink spec.

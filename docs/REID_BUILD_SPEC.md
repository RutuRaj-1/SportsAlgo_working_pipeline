# REID_BUILD_SPEC.md — P0/P1 appearance build spec (implementable sections)
> Sections Claude Code implements from. Decisions/rationale live in REID_BUILD_LOG.md + FINDINGS_AND_DECISIONS.md.
> Each section carries: READ FIRST · CREATE/MODIFY · CONFIG KEYS · BEHAVIOR · OUTPUT SCHEMA · ACCEPTANCE · CONSTRAINTS · OUT OF SCOPE.
> Implementation order: §1 ✓DONE → §8 det_idx join-fix (eval prerequisite for ANY model) → [§7 loud-GMC + §5 neg-graph, independent, parallel] → real Phase-B B2 on 1-part (BASELINE) ∥ §9 train 5-part sports model (owner-directed) → §4 AFLink (best model, real floor) → §3 (minimal; contention CUT) → §6 max_age.
> STATUS: §1 IMPLEMENTED+VALIDATED. §3–§9 specs below. PHASE B DONE: B1 no swaps; B2 weak but JOIN-limited → §8 first. **OWNER DIRECTION (session 18):** upgrade to a 5-part sports ReID model (§9) — this RELAXES the inference-only lock. §8 is the shared eval prerequisite; 5-part training proceeds in parallel and must BEAT the 1-part baseline on the post-§8 B2.

---

## §1 — Stage 2b: Embedding precompute   [IMPLEMENTED + VALIDATED 2026-06-24 — all 14 acceptance criteria pass; PRTreID primary loaded]

**Goal.** A standalone stage that computes a part-based ReID embedding per NMS-kept detection and writes them to parquet keyed (frame_id, det_idx). PRODUCER ONLY — nothing consumes the output yet (the Stage 3/4 join is §3). The stage must run, checkpoint, and validate independently.

**READ FIRST (load before writing code):**
- `src/config.py` — config conventions; the "Experimental Det+Track Pipeline" block (add REID_* there).
- `src/exp_det_track/stage_1_detect.py` — REUSE its video decode / frame-read path for FULL-RES crops.
- `src/exp_det_track/stage_2_nms.py` — `load_nms_detections()`; the `nms_kept` gate; output schema (the join key source).
- `src/exp_det_track/run.py` — stage orchestration + checkpoint pattern; insertion point for 2b.
- PRTreID/BPBReID repo + weights — model load + per-part embedding/visibility API + the **test transform**.
- `CLAUDE.md` — repo conventions.

**WEIGHTS — RESOLVED 2026-06-23 (Option C confirmed, verified via a live sn-gamestate run log + the GSR paper).** PRTreID's own repo Releases tab is empty, BUT the SoccerNet-GSR baseline checkpoint IS published on Zenodo and auto-downloaded by sn-gamestate/tracklab — it loads inference-only. DECISION: **REID_BACKEND=prtreid** (sports-domain, inference-only, NO training run). BPBReID = fallback only. Two Zenodo artifacts:
- `prtreid-soccernet-baseline.pth.tar` (PRTreID SoccerNet-trained weights) — Zenodo record 10653453, MD5 9633825232bc89f23a94522c5561650e.
- `hrnetv2_w32_imagenet_pretrained.pth` (HRNet-W32 backbone the checkpoint sits on) — Zenodo record 10604211, MD5 58ea12b0420aa3adaa2f74114c9f9721.

**DO THESE FIRST (set config values + preprocessing + the load path; if they fail, STOP and report):**
1. Model-load path: pip-install or vendor the VlSomers/prtreid package (torchreid fork; setup.py present) OR reuse sn-gamestate/tracklab's prtreid wrapper. Check dependency/torch compat against the RunPod base image. Download both Zenodo checkpoints (VERIFY MD5). Instantiate HRNet-W32 + PRTreID; load the baseline .pth.tar inference-only (eval, no grad); the role/team head layers will be discarded on load — that is EXPECTED, we ignore them. Extract per-part embedding + per-part visibility (BPBReID part-based). Do NOT silently proceed on a broken load.
2. Read the prtreid **test transform** (prtreid.yaml / prtreid repo configs) for crop preprocessing: pad-to-aspect vs stretch-to-384×128 + normalization. Match it. From the loaded model set `REID_EMBED_DIM` and `REID_NUM_PARTS` — model-determined (do not hardcode).
   > RESOLVED 2026-06-24: transform = **stretch** (direct resize to 384×128, no pad) + ImageNet norm, matching the torchreid test default. NUM_PARTS=**1**, EMBED_DIM=**256** — single foreground-body embedding via gwap pooling; the SoccerNet baseline is NOT 5-part. Affects §3/§4 similarity math (single-vector cosine × one visibility scalar).

**CREATE:** `src/exp_det_track/stage_2b_embed.py`
**MODIFY:** `src/config.py` (REID_* block) · `src/exp_det_track/run.py` (insert Stage 2b after Stage 2, before Stage 3; checkpoint; gate by `REID_EMBED_ENABLED`)

**CONFIG KEYS (env-driven, NO literals in code; defaults shown):**
`REID_EMBED_ENABLED` (bool, default False until a backend checkpoint loads inference-only, then flip True) · `REID_BACKEND` (str, "prtreid"; "bpbreid" = fallback) · `REID_MODEL_PATH` (str) · `REID_HRNET_PATH` (str, HRNet-W32 backbone — PRTreID needs backbone + checkpoint) · `REID_INPUT_H` (int, 384) · `REID_INPUT_W` (int, 128) · `REID_EMBED_DIM` (int, =256 RESOLVED) · `REID_NUM_PARTS` (int, =1 RESOLVED) · `REID_BATCH_SIZE` (int) · `REID_MIN_BBOX_H` (int, 96) · `REID_USE_FP16` (bool, True) · reuse `VRAM_CAP_GB` / `VRAM_SAFETY_MARGIN_GB`.

**BEHAVIOR:**
1. Read `stage_2_nms_detections.parquet`; keep `nms_kept==True` via `load_nms_detections()` (preserves frame_id, det_idx).
2. Re-decode the source video (REUSE Stage 1's frame-read) for FULL-RES frames; crop each kept box.
3. Min-size gate: box height < `REID_MIN_BBOX_H` → `embed_valid=False`, `embed_skip_reason="below_min_height"`, NO inference, LOUD running-count log. Partially-OOB box unusable after clamp → `embed_valid=False`, reason `"crop_oob"`.
4. Preprocess to `REID_INPUT_H`×`REID_INPUT_W` matching the model's test transform (from OPEN-2).
5. Load the ReID model ONCE (eval, no_grad). Batch at `REID_BATCH_SIZE`. Get per-part embedding + per-part visibility. NaN → `embed_valid=False`, reason `"model_nan"`, loud.
6. ASSERT model output dims == (`REID_NUM_PARTS`, `REID_EMBED_DIM`); LOUD-FAIL on mismatch (no silent reshape).
7. Free model + `torch.cuda.empty_cache()` BEFORE the stage returns (must not stay resident into the concurrent Stage 3/4 passes).
8. Write `stage_2b_embeddings.parquet` (schema below); fp16 if `REID_USE_FP16`.
9. `REID_EMBED_ENABLED=False` → skip stage with a loud INFO log; pipeline proceeds unchanged.
10. Enabled but weights missing/unloadable → LOUD FAIL (no silent skip).

**OUTPUT SCHEMA (`data/experiments/<exp>/pipeline/stage_2b_embeddings.parquet`):**
- `frame_id` i64, `det_idx` i64 — join key, unique per row
- `embedding` fixed-size list<float16>, length `REID_NUM_PARTS*REID_EMBED_DIM` (row-major parts)
- `part_visibility` fixed-size list<float16>, length `REID_NUM_PARTS`
- `embed_valid` bool · `embed_skip_reason` str ∈ {"", "below_min_height", "crop_oob", "model_nan"}
- Row count == nms_kept count (invalid rows carry null/zero embedding + a reason).

**ACCEPTANCE (Antigravity verifies):**
- Parquet exists; schema + dtypes exact; (frame_id, det_idx) unique; row_count == nms_kept count.
- `embed_valid` True-rate ≈ fraction of kept dets with height ≥ `REID_MIN_BBOX_H`; every False row has a non-empty reason; loud skip-count line in logs.
- VRAM peak < `VRAM_CAP_GB`; no ReID allocation resident after the stage (check into Stage 3 start).
- Dim-mismatch assert present and fires.
- `REID_EMBED_ENABLED=False` ⇒ downstream stages byte-identical to a pre-2b run.
- No config literals in `stage_2b_embed.py`.

**CONSTRAINTS TOUCHED:** 40GB VRAM (load-once-free); loud failure (skip/weight-missing/dim-mismatch all loud); config-driven; concurrency (free before Stage 3/4).

**OUT OF SCOPE for §1 (do NOT build now):** Stage 3/4 consumption/join (§3); the track-level aggregate (consumer-side, §3); AFLink use (§4). No consumer wiring.

---

## §3 — In-tracker gated appearance (Stage 3/4 cost)   [SPEC — PHASE B UPDATE: contention-arbitration CUT (B1); re-acq = soft tiebreaker, pending a real B2 after the §8 join fix]

**Goal.** Consume `stage_2b_embeddings.parquet` in the Stage 3/4 association cost. Two modes: (a) **re-acquisition veto** of coasting/lost tracks — the grounded primary; (b) **contention arbitration** for mid-track swaps — ships DEFAULT-OFF, gated on Phase-B B1. Maintain the per-track cached aggregate (the fork-1 cache). The negative graph (§5) is built here and consumed here.

**Similarity (BPBReID-confirmed; num_parts=1):** `sim(track,det) = cos(track.embed_agg, det.embedding)` when both `embed_valid` (single foreground vector × one visibility scalar). If either invalid/absent → appearance term = 0, behaves as today's IoU-only. (With the §9 5-part checkpoint this becomes the real visibility-weighted mean over mutually-visible parts — BPBReID's standard distance, occlusion-robust by construction.)

**READ FIRST:** `tracker/matching.py` (`iou_cost`, `cascade_match`); `tracker/boosttrack.py` (`Track`, `Detection`, `Track.update`); `stage_3_track_forward.py` / `stage_4_track_backward.py` (detection loaders — add the embedding join); `stage_2b_embeddings.parquet` schema; REID_BUILD_LOG.md.

**CREATE/MODIFY (additive — MUST degrade to today's IoU-only when embeddings absent):**
- `Detection` (+`embedding`, +`part_visibility`, +`embed_valid`) — populated by the loader's left-join of stage_2b on `(frame_id, det_idx)`.
- `Track` (+`embed_agg` running visibility-weighted mean, +`embed_w`) — updated in `Track.update()` only on a matched `embed_valid` detection.
- `matching.iou_cost` — appearance modifier after the existing HMIoU+Soft-BIoU matrix.
- `stage_3/4` loaders — the left-join.

**CONFIG KEYS (env-driven):** `REID_APP_REACQ_ENABLED` (bool) · `REID_APP_REACQ_FLOOR` (float, **PENDING B2**) · `REID_APP_MIN_TRACK_AGE` (int, =10 from M3) · `REID_APP_CONTEST_ENABLED` (bool, **default False — gated on B1**) · `REID_APP_CONTEST_MARGIN` (float, ≤0.20 from M1; **PENDING B3** if enabled) · `REID_APP_WEIGHT` (float, **PENDING**) · `NEG_GRAPH_MIN_OVERLAP` (int, =3).

**BEHAVIOR:**
1. Aggregate: `Track.embed_agg` = visibility-weighted running mean over the track's matched valid embeddings; used only once `track age ≥ REID_APP_MIN_TRACK_AGE`.
2. **Re-acquisition veto (primary; owns short-gap fragmentation; makes §6's short max_age safe):** when a *coasting* track (`time_since_update>0`) is a candidate and both sides valid, if `sim < REID_APP_REACQ_FLOOR` → that pairing infeasible (cost=∞). Appearance never *creates* a match here — it only blocks a wrong re-bind.
3. **Contention arbitration — CUT per Phase-B B1/B3** (zero sustained mid-track swaps; contested margins ~0.01–0.03 cosine, inside the noise band). Do NOT build this unless a future measurement on a representative clip reverses B1. [Original design, parked: gated by `REID_APP_CONTEST_ENABLED` (default False), subtract `REID_APP_WEIGHT·sim` from contested entries within `REID_APP_CONTEST_MARGIN`.]
4. **Negative graph (built here, §5):** increment co-existence counters for confirmed tracks active+overlapping per frame; `> NEG_GRAPH_MIN_OVERLAP` ⇒ mutual-exclusion edge; veto any re-acquisition that violates it.
5. Appearance applies in the **confirmed** cascade stage only; tentative stays motion-led.

**ACCEPTANCE (Antigravity):** `REID_APP_REACQ_ENABLED=False` ⇒ byte-identical to today. With re-acq on: short-gap fragmentation (lost→new-ID within max_age) reduced; no negative-graph violation; appearance never flips a confident lone motion match. Contention path off unless B1 enables it (zero cost when off). Loud log when appearance skipped (invalid/immature/absent).

**CONSTRAINTS:** config-driven; loud skips; additive/degrade-safe; gating discipline (motion proposes, appearance disambiguates, never frame-global).

**PHASE B OUTCOME:** B1 ⇒ contention-arbitration CUT (above). B2 ⇒ `REID_APP_REACQ_FLOOR` is at most a weak ~0.75 tiebreaker, NOT a hard veto, and is UNDER-MEASURED (n=2, lossy join). Do NOT finalize the floor or even confirm §3 re-acq earns its place until §8 (det_idx join) lands and B2 is re-run with real coverage on a representative clip. §3 may reduce to a thin penalty term or be skipped.

---

## §4 — Appearance-augmented AFLink + face gallery (Stage 6)   [SPLIT (Session 21): §4a = neg-graph veto BUILDABLE NOW (model-independent); §4b = appearance + face gallery GATED on §9 + real B2. The 0.92/0.75 floors are baseline numbers, NOT ship floors.]

> **Session-21 SEQUENCING (Option a):** §4 splits. **§4a** = the §5 neg-graph veto wired into `score_pair` (pure temporal co-presence, no embedding, no model) — build now; `AFLINK_APP_ENABLED` stays False, only `NEG_GRAPH_ENABLED` exercised. **§4b** = the appearance term (`AFLINK_APP_SIM_FLOOR` ← real post-§9 B2) + face-gallery reentry — BLOCKED on §9's best model. Antigravity confirmed §4a has NO blockers (decision-log 2026-06-26T13:35). Evidence: `FINDINGS_AND_DECISIONS.md` §12.2.

**Goal.** Augment AFLink's pluggable `score_pair()` with a PRTreID tracklet-aggregate appearance term + a face-gallery reentry check, to stitch long-gap REENTRY tracklets AND absorb the Stage-5 merge orphans (`ORPHAN_ID_START=200001`). Same two-injection-point architecture — NO new injection point (orphans flow through the AFLink scorer, which already runs over the whole post-merge table). Negative-graph veto (§5) applies.

**Why §4 leads (Phase-A grounded):** M2 showed geometric AFLink fails at cost≈1.0 for long-gap reentry (stale Kalman boxes carry no signal) → appearance is mandatory here, highest-confidence win. The 1-part embedding is robust at the tracklet-aggregate level (occlusion averages out across a track's frames), unlike the in-tracker per-frame case.

**Tracklet aggregate (BPBReID-confirmed):** per tracklet, visibility-weighted mean of its valid (`embed_valid`) per-detection embeddings (join stage_2b `(frame_id, det_idx)` ↔ the tracklet's original rows via box match). No-valid-embedding tracklets → appearance-absent branch (motion-only). Mirrors the GSR baseline's own per-tracklet averaging.

**READ FIRST:** `stage_6_aflink.py` (`score_pair`, the loop, `AFLINK_*` config); `stage_5_merge_tracks.py` (`ORPHAN_ID_START=200001`, orphan population); `stage_2b_embeddings.parquet`; the face gallery (`merge_render/`, InsightFace/AdaFace); REID_BUILD_LOG.md.

**CREATE/MODIFY:** a tracklet-embedding aggregator (joins stage_2b to the post-merge table) · `stage_6_aflink.py::score_pair()` (augment + sequential gates) · config keys.

**CONFIG KEYS (env-driven):** `AFLINK_APP_ENABLED` (bool) · `AFLINK_APP_SIM_FLOOR` (float, **PENDING B2** — same measurement as §3's floor) · `AFLINK_APP_WEIGHT` (float, **PENDING**) · `AFLINK_FACE_GATE_ENABLED` (bool) · `AFLINK_FACE_MIN_VOTES` (int) · reuse `AFLINK_MAX_GAP_FRAMES` / `AFLINK_MAX_DIST_PX` / `AFLINK_SCORE_THRESH` · `NEG_GRAPH_MIN_OVERLAP`.

**BEHAVIOR — sequential gates (cheap→expensive; motion proposes):**
1. **Motion/temporal feasibility (existing):** pairs within `AFLINK_MAX_GAP_FRAMES` + `AFLINK_MAX_DIST_PX`.
2. **Negative-graph veto (§5):** pair shares a `>NEG_GRAPH_MIN_OVERLAP` co-existence edge ⇒ infeasible, skip.
3. **Appearance:** `app_sim = cos(agg_i, agg_j)`. Both aggregates valid and `app_sim < AFLINK_APP_SIM_FLOOR` ⇒ reject (different identity). Else fold `app_sim` into the score (replaces geometric-only heuristic; weight `AFLINK_APP_WEIGHT`). Either aggregate absent ⇒ existing geometric score (degrade).
4. **Face vote (last, optional):** if `AFLINK_FACE_GATE_ENABLED` and both tracklets have face matches, require ≥ `AFLINK_FACE_MIN_VOTES` consistency. Low-recall/high-precision booster — acts only when faces present; never blocks on face-absence.
5. **Stitch** pairs above `AFLINK_SCORE_THRESH` (existing solver). The 200001+ orphans are ordinary candidates → absorbed by the same scorer.

**ACCEPTANCE (Antigravity):** 200001+ orphan count reduced post-AFLink vs motion-only baseline; long-gap REENTRY new-ID count reduced; IDF1/HOTA improvement on the labeled clip. No stitch between tracklets co-existing `>NEG_GRAPH_MIN_OVERLAP` frames (count of vetoed stitches logged loudly). `AFLINK_APP_ENABLED=False` ⇒ identical to today's geometric AFLink. Appearance-absent tracklets degrade to geometric scoring (no crash).

**CONSTRAINTS:** two injection points only (NO appearance into Stage-5 merge); config-driven; loud vetoes; degrade-safe.

**PHASE B OUTCOME (blocking):** B2 could only measure 2/31 reentry events (lossy IoU embed→track join) → `AFLINK_APP_SIM_FLOOR` ~0.75 is an n=2 PLACEHOLDER, not shippable. Prereqs before building §4: (1) §8 det_idx join fix; (2) re-run B2 for a real predecessor↔successor separation; (3) confirm clip representativeness (same-kit vs casual). If appearance stays weak on a representative clip, §4 reduces to face-gallery-only reentry. `AFLINK_APP_WEIGHT` also PENDING.

---

## §5 — Negative-graph global enforcement   [SPEC — buildable NOW, no Phase-B dependency; consumer = §3 + §4 ONLY per Session-20 DECISION A]

**Goal.** ONE shared mutual-exclusion structure: tracks/tracklets overlapping `>NEG_GRAPH_MIN_OVERLAP` frames cannot share an identity. Built once, consumed as a HARD infeasibility at its **two** single-namespace identity consumers — **§3 (in-tracker re-acq)** and **§4 (AFLink stitch)**. Salvaged from the old `bodyreid` branch.

> **Session-20 DECISION (A) — do NOT wire into Stage-5.** The earlier §5 text instructed wiring the neg-graph into the Stage-5 fwd×bwd merge as a third consumer. That is RETIRED: Stage-4 is a full reverse re-tracking, so a *correct* fwd↔bwd merge pairs two views of the SAME player that fully temporally overlap (≫3 shared frames) — a `>3`-frame mutual-exclusion edge would forbid ~every correct merge. **Stage-5 stays motion-only** (matches §4 CONSTRAINTS "two injection points only" + `SESSION_HANDOFF.md` §4). Full evidence: `docs/REID_S5_NEG_GRAPH_WRITEOFF.md` + `FINDINGS_AND_DECISIONS.md` §11.

**READ FIRST:** `tracker/matching.py` (where §3 builds co-existence); `stage_6_aflink.py` (§4 `score_pair` consumer); the salvaged primitive + unit-test in `docs/REID_S5_NEG_GRAPH_WRITEOFF.md` §5.

**CREATE/MODIFY:** restore `tracker/neg_graph.py` VERBATIM from the write-off §5 (`NegativeGraph` + `build_negative_graph`, edge when `|frames_a ∩ frames_b| > min_overlap`; expose `is_mutually_exclusive(id_a, id_b)`) · consume it in the §3 cost and the §4 `score_pair` veto (cost=∞ for excluded pairs). **Do NOT touch `stage_5_merge_tracks.py`.**

**CONFIG KEYS:** `NEG_GRAPH_ENABLED` (bool, default False) · `NEG_GRAPH_MIN_OVERLAP` (int, =3 → strictly `>3` frames).

**BEHAVIOR:** count per-frame co-presence of confirmed track_ids (single namespace); pairs exceeding the threshold get a mutual-exclusion edge; the §3 and §4 consumers forbid stitches/re-acquisitions that would unify an excluded pair.

**ACCEPTANCE:** no final track is the stitch/re-acq of two tracklets co-existing `>NEG_GRAPH_MIN_OVERLAP` frames; count of prevented stitches/re-acqs logged loudly; `NEG_GRAPH_ENABLED=False` ⇒ no-op (byte-identical). Stage-5 output unchanged in all cases (not a consumer).

**CONSTRAINTS:** ONE shared structure (not multiple builds); hard infeasibility (not soft cost); two consumers only (§3, §4); config-driven; loud.

---

## §6 — max_age / lifecycle   [SPEC — value PENDING gap histogram; implement AFTER §3 re-acq + §4 exist]

**Goal.** Shorten `TRACKER_MAX_AGE` and rely on §3 appearance-gated re-acquisition (short gaps) + §4 AFLink/gallery (long gaps) to recover identity — killing ghost-coast phantom Kalman boxes that poison the negative graph. The VALUE comes from a gap-length histogram, NOT a guess.

**DEPENDENCY (ordering):** do NOT shorten max_age before §3 re-acq + §4 exist — shortening without appearance re-acquisition would INCREASE fragmentation. Sequence: §4 → §3 → §6.

**READ FIRST:** `tracker/boosttrack.py` (`max_age`, `time_since_update`, deletion + Kalman coast); `config.py` (`TRACKER_MAX_AGE`, live=60).

**MODIFY:** `config.py::TRACKER_MAX_AGE` (value PENDING).

**MEASUREMENT FIRST (Antigravity; can piggyback on Phase B):** gap-length histogram = frames between a track's last real detection and its true reentry, split by cause (occlusion vs off-edge crop sweep). Choose `TRACKER_MAX_AGE` to cover the short-gap re-acquirable population and retire the long blind coast (the long tail is §4's job).

**BEHAVIOR:** shorter max_age → fewer phantom edge-coast boxes → cleaner negative graph; §3 re-acq recovers identity within the window; beyond it → §4.

**ACCEPTANCE:** phantom-box count (kalman-coast rows at frame edges) reduced; negative-graph false-overlap poisoning reduced; NO net increase in unrecovered fragmentation (§3+§4 catch them); the value traces to the histogram.

**PENDING MEASUREMENT:** `TRACKER_MAX_AGE` ← gap-length histogram.

---

## §7 — Loud-GMC failure logging   [SPEC — buildable NOW, no Phase-B dependency, P2 hygiene]

**Goal.** Raise the silent DEBUG affine-estimation failure returns in `gmc.py` to a loud level. GMC is robust (Phase-A: inliers ≥529 through a 90px/frame swing) — pure hygiene to satisfy the loud-failure constraint, NOT a behavior fix.

**READ FIRST:** `tracker/gmc.py` — the four affine-estimation return paths (too-few-features / too-few-matches / RANSAC-fail / too-few-inliers) AND the existing incomplete WIP (`_fail_streak` / `_frame_counter`, declared-but-unused per decision-log 2026-06-24T06:43Z).

**MODIFY:** `gmc.py` — change those four failure-return logs DEBUG → WARNING, each with a reason + running count. The frame-read failure path ALREADY logs loudly — leave it. Finish OR remove the `_fail_streak`/`_frame_counter` WIP (per CLAUDE.md §2, prefer removing if unused).

**CONFIG KEYS:** none (logging-level change). Add `GMC_LOG_FAILURES` (bool) only if a toggle is explicitly wanted — else keep minimal.

**ACCEPTANCE:** each of the 4 affine-estimation failure paths emits a WARNING with a reason; no silent DEBUG-only returns remain; frame-read path unchanged; GMC math byte-identical (no behavior change); the dead WIP resolved.

**CONSTRAINTS:** loud failure; surgical (don't touch GMC math); simplicity (no speculative config).

---

## §8 — Fix the embed→track linkage (det_idx propagation)   [SPEC — buildable NOW; PREREQUISITE for a real B2 and for §4/§3]

**Goal.** Make Stage-2b embeddings join to track rows EXACTLY, by carrying the source `det_idx` through Stage 3/4 onto each track row — eliminating the lossy IoU join that crippled Phase-B B2 (only 2/31 reentry events had both predecessor+successor embeddings; ~17% of valid embeddings unmatched). This unblocks the measurement that decides §4.

**Why (Phase-B grounded):** embeddings are keyed `(frame_id, det_idx)`; track rows (Stage 3→9) carry only `(frame_id, track_id, box)`. Joining by IoU loses Kalman-shifted boxes and all 200001+ backward-orphans. A direct key removes the ambiguity.

**READ FIRST:** `stage_3_track_forward.py` / `stage_4_track_backward.py` (how detections become track rows; is the source det index available at assignment?); `tracker/boosttrack.py` (`Detection`, `Track.update` — does the matched detection's index survive?); `stage_5_merge_tracks.py` → `stage_9_emit.py` (carry the column through, like `box_source`/`is_synthetic`); `stage_2b_embeddings.parquet` schema; PIPELINE_STATE.md §C (schema-carry pattern).

**CREATE/MODIFY:** thread a `src_det_idx` (i64, -1 for synthetic/no-detection rows) from the matched detection in Stage 3/4 → through Stage 5/6/7 → into `stage_9_final.parquet`, mirroring how `box_source` is carried. Backward-pass/orphan rows with a real detection must carry their det_idx too.

**CONFIG KEYS:** none (schema change).

**BEHAVIOR:** on each confirmed match, record the assigned detection's `det_idx` on the track row for that frame; propagate unchanged downstream; synthetic/backfilled rows get `src_det_idx = -1`. The embed join then becomes an exact `(frame_id, src_det_idx)` ↔ `(frame_id, det_idx)` merge.

**ACCEPTANCE (Antigravity):** ≥99% of `box_source=="original"` track rows in `stage_9_final.parquet` carry a valid `src_det_idx` exact-matching a Stage-2b `(frame_id, det_idx)`; synthetic rows are -1; re-running the Phase-B join via the key (not IoU) recovers ≥99% of original-row embeddings (vs 82.8% via IoU) and raises B2 event coverage well above 2/31. No change to tracking behavior (additive column only).

**CONSTRAINTS:** additive schema column (don't perturb existing columns/indices); loud on any original row that should carry a det_idx but doesn't.

**OUT OF SCOPE:** the alternative (re-embedding Stage-5 boxes directly) — only pursue if threading det_idx proves infeasible in the tracker.

---

## §9 — ReID model upgrade: 5-part sports model (training workstream)   [SPEC — OWNER-DIRECTED, session 18 · ROUTE 1 SELECTED (Session 21) · 1-part blocker CONFIRMED + BPBReID interim probe PROPOSED (Session 22)]

**Goal.** Replace the 1-part foreground embedding with a **5-part** (head / upper-torso / lower-torso / legs / feet) **+ foreground** PRTreID/BPBReID model that is occlusion-robust by part decomposition (BPBReID's visibility-weighted mutually-visible-part distance) and sports-domain. Rationale: BPBReID's own analysis argues a single global embedding is theoretically weak under partial observation; a part model down-weights occluded regions instead of pooling the occluder in.

**CONSTRAINT CHANGE (record loudly):** this **relaxes the locked `inference-only / no-training` constraint** (owner-directed, session 18). It also revisits the prior `DECISION` "do not chase 5-part now" — superseded by owner direction. The 40GB VRAM ceiling, config-driven, loud-failure constraints still hold.

**FACT (verified 2026-06-24; CONFIRMED FROM CHECKPOINT CONFIG 2026-06-26, FINDINGS §13):** there is **no released 5-part SPORTS checkpoint**. The only public sports ReID weights are the 1-part `prtreid-soccernet-baseline.pth.tar` — and its embedded yacs config is now read directly: `masks.parts_num=1`, `parts_names=['id']`, `test_embeddings=['globl']`, `dim_reduce_output=256`, `pooling=gwap`. So it is **genuinely 1-part end to end** (a single global body vector), NOT a 5-part collapsed to foreground — the blocker is real, evidence-backed. 5-part + sports therefore REQUIRES training. The architecture already supports it (BPBReID default is k=5).

**ROUTE SELECTED (Session 21): Route 1** (PRTreID native `parts_num=5` on SoccerNet-GSR/Tracking). Route 2 = fallback; Route 3 = after 1/2. **OWNER-GATE:** the RunPod training run must be owner-authorized; chat scopes the runbook. **Ship gate:** must beat the 1-part B2 — **AUC > 0.6606 AND true-pair mean > 0.8618** — by a meaningful margin (else 1-part stays).

**INTERIM PROBE (Session 22, PROPOSED — FINDINGS §13, owner-confirm pending):** before/parallel to the Route-1 training run, evaluate a **released BPBReID 5-part Occluded-Duke checkpoint (pedestrian, inference-only — NO training)** as a third B2 arm (A=1-part sports baseline, B=BPBReID 5-part Occluded-Duke, C=§9 5-part sports). Purpose: cheaply test whether **part-decomposition itself** lifts B2 separability on our footage, decoupled from the sports-domain question, and TARGET the same-kit/similar-appearance hard events specifically. Crop discipline load-bearing (confirm the Occluded-Duke test transform pad-vs-stretch; reuse Stage 2b crop path; min-height gate). De-risks Route 1; does NOT gate §4a or the §9 owner-gate.

**HARD PREREQUISITE — §8 first.** A 5-part model cannot be benchmarked without an exact embed→track join. Do §8, run the real B2 on the current 1-part model = the **BASELINE**. The 5-part model must beat it on a representative clip, else it is not worth shipping.

**ROUTES (pick after the §8 + baseline-B2 step; Route 1 recommended):**
- **Route 1 — PRTreID native training (RECOMMENDED, cleanest).** Clone `VlSomers/prtreid` + `SoccerNet/sn-gamestate`. In `prtreid.yaml` set `model.bpbreid.masks.parts_num=5` (confirm exact yacs key), `training_enabled=True`; the pipeline auto-extracts a Torchreid-compatible ReID dataset from SoccerNet-Tracking and trains on the HRNet-W32 backbone we already have. Discard team/role heads at inference (as today). Output: a 5-part sports checkpoint.
- **Route 2 — BPBReID 5-part transfer.** Start from a released BPBReID 5-part checkpoint (Occluded-Duke / Market, pedestrian domain), fine-tune on **SoccerNet-ReID** (`SoccerNet/sn-reid`, 340,993 labelled player thumbnails). Warm-start → fewer epochs; domain-adapts pedestrian→sports.
- **Route 3 — own-footage adaptation (best domain match; do AFTER Route 1/2).** Auto-annotate via **tracklet pseudo-labels**: each clean tracklet = one pseudo-identity. **Synergy:** the §5 negative graph gives FREE hard negatives (co-present tracks are guaranteed different identities) — use it to mine triplets. Fine-tune the Route-1/2 model on Pixellot crops. **Caveat (high):** tracker errors contaminate pseudo-labels (circular) — filter to high-confidence tracklets, enforce the neg-graph constraint, manual spot-check. Cross-clip identity still needs the face gallery, not body ReID.

**Stage 2b compatibility (low effort):** `stage_2b_embed.py` already reads `num_parts`/`embed_dim` from the checkpoint's embedded config (authoritative) — swapping in a 5-part checkpoint needs **no Stage 2b code change**, only config (`REID_NUM_PARTS=5`, `REID_EMBED_DIM` per checkpoint). Schema changes: `embedding` length = 5×embed_dim (or per-part list), `part_visibility` length = 5. §3/§4 similarity then uses the real visibility-weighted mutually-visible-part distance.

**Hardware:** train on RunPod RTX 6000 Ada (48GB) / A100-class — feasible; BPBReID/PRTreID training is hours on this data. Keep the 40GB working ceiling.

**ACCEPTANCE:** a 5-part sports checkpoint that loads inference-only into Stage 2b (num_parts=5, no NaN, model freed, no leak); on the post-§8 B2 (representative clip), part-based predecessor↔successor separation **beats the 1-part baseline by a meaningful margin**; occluded-frame crops degrade gracefully (visibility down-weights the occluded parts). If it does NOT beat the baseline, do not ship it — the 1-part stays and the bottleneck is elsewhere.

**CONSTRAINTS:** training now allowed (owner-directed) but everything downstream stays inference-only; config-driven; loud failure; 40GB ceiling; discard team/role heads.

**OUT OF SCOPE:** changing the tracker or the two-injection-point architecture; jersey-color/team grouping (still forbidden).

---

## §10 — JERSEY_MODE: toggleable kitted-game domain mode   [SPEC — HIGH-LEVEL; OCR sub-spec PENDING owner footage answers (§10.6) · OWNER-SCOPED · ADDS a domain mode, does NOT replace casual architecture]

> **Session 24 (2026-06-26, chat).** A SECOND deployment domain: JERSEY GAMES — two distinct kitted teams, goalies, sideline pedestrians — where jersey-number OCR + jersey-aware upstream become available. Casual mode is the default and stays the primary build. This §10 is HIGH-LEVEL by owner direction; the OCR detail (model, thresholds, keyframe policy) is PENDING the §10.6 footage answers. Full rationale + research landscape: `FINDINGS_AND_DECISIONS.md §14`.

**ACCEPTANCE INVARIANT (blocking, governs the whole section):** `JERSEY_MODE=False` ⇒ the casual pipeline is **byte-identical** (SHA256 of `stage_9_final.parquet` unchanged — the same test §4a passed). Every key below defaults OFF and is **structurally unreachable** when `JERSEY_MODE=False` (a hard gate, not a zero weight).

### §10.1 — Domain premise + honesty (FINDING, high)
- Jersey numbers are **low-recall, high-precision** — structurally like the face gallery, NOT like body-ReID. SoccerNet's own task: numbers visible on a small subset of a tracklet, with a dedicated `-1` no-number class. Best open pipeline (Koshkina, CVPR 2024, `github.com/mkoshkina/jersey-number-pipeline`) = 87.4% **tracklet-level** soccer accuracy on broadcast res, after temporal aggregation over legible frames. On grassroots Pixellot zoom (p50 player height ~134px) the number region is a fraction of that — plausibly the same brutal regime as the ~15–18px face. **Scope as tracklet-level votes that fire on a MINORITY of tracklets; never promise per-frame number reads; emit `-1` freely.** Mirrors the face-recall reality (Primer "what's been tried").
- Field shape (SoccerNet 2025): accuracy frontier is VLMs (Qwen2-VL, LLaMA-3.2-Vision) doing jersey/role/team as multimodal generation with tracklet majority-voting — heavyweight, offline-only. Deployable baseline = keyframe/legibility-gating → STR → temporal vote (Koshkina). Keyframe-ID module alone gave +37.8% on domain-gap test sets (grassroots IS a domain gap).

### §10.2 — Jersey OCR placement (DECISION: Stage 6.5 tracklet-level)
- **New gated Stage 6.5 "jersey vote" pass**, consuming the post-merge/post-AFLink tracklet table (operates on tracklets, like §4b's aggregator). NOT an upstream per-frame stage (numbers illegible most frames → per-frame OCR is wasted compute); NOT an in-tracker §3 term (too slow/sparse to inform per-frame association). Reuses the Stage 2b crop path (full-res, aspect-preserving, loud min-size skip).
- Emits per-tracklet `jersey_number` (i64, `-1`=none) + `jersey_conf` (f32) + `jersey_votes` (i64). Digit-wise temporal majority over legible keyframes.
- Model: **Koshkina baseline first** (legibility classifier + STR; license-check the weights); VLM (Qwen2-VL) held as an A/B accuracy arm, measured exactly like the §13 ReID probe — a jersey arm ships ONLY if it beats a no-jersey identity baseline.
- **[PENDING §10.6]** keyframe selection policy, `JERSEY_OCR_MIN_BBOX_H`, `JERSEY_OCR_MIN_VOTES`, `JERSEY_OCR_CONF_FLOOR`, closed-set vs open-set (depends on whether rosters are known).

### §10.3 — Jersey-aware upstream (three signals, three roles)
1. **Two-team partition = HARD association constraint (highest value, lowest cost).** A red-team track cannot become a blue-team track. Structurally a neg-graph prior (§5/§11): feed team labels into the existing `NegativeGraph` as permanent cross-team exclusion edges → reuses the **already-verified §4a `is_mutually_exclusive` veto call site**. Team derived by kit-color clustering + mean-x (SoccerNet method). ALLOWED in JERSEY_MODE (forbidden only in casual).
2. **Kit-color prior = soft tiebreaker** within the motion-plausible candidate set (gating discipline unchanged: motion proposes). Strictly weaker than the hard partition; optional.
3. **Goalie/referee/pedestrian special-casing** — a coarse role/kit classifier flags non-field-players for rejection or a separate namespace so they don't pollute the two-team partition. Reference: SoccerNet GSR role head (player/goalkeeper/referee/other).
- `DECISION` — number = long-term identity anchor; team/kit = grouping prior + hard partition; both feed association, neither overrides confident motion.

### §10.4 — Interaction with existing work
- **Number vs face gallery: COMPLEMENTARY** (fail on different frames — number needs a legible back, face a legible front; fusing raises the any-long-term-ID fraction). `FLAG (high)` — face gallery weights are commercial-license-blocked (AdaFace + InsightFace buffalo_l non-commercial, decision-log 2026-06-26T19:30); in a commercial jersey deploy, **number may be the ONLY usable long-term anchor** → elevates jersey priority.
- **Team partition vs §5 neg-graph: free hard negatives, same machinery** (static partition the neg-graph already enforces; minimal new code).
- **Jersey mode vs §9 5-part ReID:** likely REDUCES reliance on body-ReID in kitted games (number + team partition carry identity where the embedding can't — esp. given the §13 cautionary result). `OPEN` — decide explicitly whether §9's training is justified primarily for the *casual* domain before authorizing the pod run.

### §10.5 — Config surface (all default OFF → casual byte-identical)
```
JERSEY_MODE                (bool, False)   master switch; False ⇒ every key below inert + unreachable
JERSEY_OCR_ENABLED         (bool, False)   Stage 6.5 jersey vote pass
JERSEY_OCR_BACKEND         (str, "koshkina")  "koshkina" | "vlm"
JERSEY_OCR_MIN_BBOX_H      (int, PENDING §10.6)  min crop height for a legibility attempt (loud skip)
JERSEY_OCR_MIN_VOTES       (int, PENDING §10.6)  tracklet votes before assigning a number
JERSEY_OCR_CONF_FLOOR      (float, PENDING §10.6) per-keyframe legibility/STR floor
TEAM_PARTITION_ENABLED     (bool, False)   hard cross-team mutual-exclusion (feeds neg-graph)
TEAM_KIT_PRIOR_ENABLED     (bool, False)   soft kit-color tiebreaker in association
ROLE_FILTER_ENABLED        (bool, False)   goalie/referee/pedestrian special-casing
```
All PENDING values come from measurement, not guesses (same rule as §3/§4 floors).

### §10.6 — Owner footage questions (BLOCKING the OCR sub-spec)
These change the OCR design substantially; do NOT assume them:
1. Same Pixellot Air NXT crop stream as casual, or a different camera/feed? (Does the Stage 2b crop path + §8 join transfer?)
2. Numbers back-only or front+back? (Back-only halves legible frames.)
3. **Rosters known in advance?** If yes → constrained closed-set classification (far higher precision) instead of open-set STR — major simplification.
4. Two teams always, or also same-team scrimmages? (Does the hard two-team partition always apply?)
5. Commercial deployment? If yes → face gallery license-blocked → jersey number becomes the PRIMARY long-term anchor (priority P2→P1).

### §10.7 — Separation guardrail (blocking)
- `JERSEY_MODE` is a hard master gate: when False, team/kit/OCR code paths are **structurally unreachable**, not weighted to zero.
- **No shared mutable kit-color state.** Kit-color lives entirely inside `TEAM_*` paths; casual neg-graph/association code never reads a kit-color field. Cross-contamination risk = a casual run silently inheriting a color prior — forbid color as an association input anywhere the `JERSEY_MODE` gate isn't active.
- Antigravity verification = the byte-identical SHA256 test (as §4a) + a grep proving no kit-color symbol is reachable under `JERSEY_MODE=False`.

### §10.8 — Sequencing (DECISION: parallel, team-partition first)
Jersey work is a **parallel domain track**, NOT in the §9-gated casual stack (no §9 dependency; team-partition reuses verified §4a machinery). Order: spec §10 → **team-partition + role-filter first** (cheap, high-value, model-independent, reuses neg-graph) → jersey OCR Stage 6.5 (Koshkina baseline → VLM A/B arm). Team-partition can land before §9; the OCR piece is gated on §10.6.

**DECISIONS-LOCKED still intact:** keep BoostTrack++; two appearance injection points (§3/§4); Stage-5 motion-only; neg-graph consumers = §3/§4 (now + team-partition, same call site); gating discipline; casual mode = no team-color grouping. Jersey mode ADDS a domain; it does not replace the casual architecture.

# FINDINGS_AND_DECISIONS.md

> Companion to `Primer_v2.md`. Consolidates everything established during the
> 2026-06-22 investigation so it lives in the repo, not only in chat. Structured as a
> diagnosed-failure register + decision log + research-landscape reference.
> Tags: `DECISION` (settled) · `FINDING` (evidence) · `CORRECTION` (revised prior claim)
> · `PROPOSITION` (proposed, pending) · `OPEN` (unresolved).

---

## 1. Diagnosed failure-mode register

`FINDING` — Overlay-tagged analysis, 94 new-ID events, representative clip:

| Cause | Count | % | Addressable by | Fix layer |
|---|---|---|---|---|
| REENTRY | 27 | 28.7% | appearance | AFLink scorer + face gallery (post-hoc) |
| OCCLUSION | 26 | 27.7% | appearance | **in-tracker Stage 3/4 cost only** |
| NEW_PLAYER | 13 | 13.8% | n/a (legitimate) | — |
| PAN_ARTIFACT | 7 | 7.4% | lifecycle/geometry | max_age + eventual world-coords |
| CHUNK_STITCH | 6 | 6.4% | disambiguate first | grep (see §7) |
| SPLIT | 5 | 5.3% | motion/appearance | secondary |
| NOISE | 5 | 5.3% | detection hygiene | low priority |
| CHUNK_GHOST | 5 | 5.3% | disambiguate first | grep (see §7) |

- `FINDING` — **REENTRY + OCCLUSION = 56% of all events, 65% of spurious (non-NEW_PLAYER) events.** Appearance targets the dominant bucket.
- `FINDING` — The ~50/50 REENTRY/OCCLUSION split means **both** injection points are load-bearing; neither is optional. OCCLUSION is mid-track ID-swap — **AFLink cannot fix it** (a connector links endpoints, it can't un-swap a tracklet that flipped mid-stream). Only in-tracker association catches it.

---

## 2. Quantified footage facts

- `FINDING` — **Box-size distribution** (16,331 dets, `exp_t1000_1088`): height p5/p25/p50/p75/p95 = 79/105/134/175/302 px; width p50 ≈ 58 px. <2% under 64 px tall; ~82% ≥96 px tall; ~59% under 64 px **wide** (width is the tight dimension). → Body crops are comfortably in-distribution for a 256×128 ReID backbone (height upsample ~1.9×); a square 128×128 backbone would distort the 2.3:1 aspect.
- `FINDING` — **GMC pan telemetry** (frame 534 region): inliers 1369→674 through the pan, never below ~529; tx tracked to −36 px/frame at peak and +49–54 px/frame on counter-swing (~90 px/frame swing), all correctly estimated. GMC handled it.
- `FINDING` — **Pixellot Air NXT architecture:** two wide-angle modules (~180° combined), VPU stitches into one panoramic; the zoom/broadcast stream is a **digital crop from the stitched panorama**. The stitch seam and wide-angle distortion are inherited by the zoom. (Sources: Pixellot S2/Air NXT installation + product docs.)

---

## 3. Root-cause corrections

- `CORRECTION` — **Frame 534 was NOT a GMC failure.** A prior hypothesis (and one internal note) attributed the stacked-box artifact to silent GMC failure during fast pan. Telemetry refutes it: GMC was compensating correctly at 534. **Actual cause:** tracks **coasting on Kalman with no detection** as the crop window swept players toward/off the frame edge (boxes stacked at the edge, `[kalman]`-tagged, `Synth:5`), dying at `max_age`, then re-emerging as new IDs. This is the crop-window-over-static-panorama signature, not a motion-model failure.
- `CORRECTION` — **Pan is not "never fast."** Primer v1 said slow-to-medium only. Fast pans occur on transitions; GMC absorbs them. Both halves matter: the premise was wrong, but the feared consequence (GMC breakage) doesn't materialize.
- `CORRECTION` — **Chunk fragmentation was over-claimed as "ruled out."** The test ran on `N_CHUNKS=1` data (no real boundaries); it shows chunking didn't hurt *that* run but does **not** validate the multi-chunk RunPod path. Status: low-risk (two defenses), untested for N>1.
- `CORRECTION` — **Frozen foundation embeddings are not the ReID answer.** An early lean toward frozen DINOv2 was wrong: the 2026 benchmark shows zero-shot DINOv2/CLIP/SigLIP2 rank *below* OSNet for ReID retrieval. Self-supervised features are strong for dense tasks, poor as off-the-shelf identity rankers.

---

## 4. Architecture decisions

- `DECISION` — **Do not swap BoostTrack++.** It's a competitive sports motion tracker (Soft-BIoU ≈ ExpansionIoU lever; ORB-GMC; ROCM velocity decay). The missing capability is appearance, not motion machinery.
- `DECISION` — **Add appearance as a gated modality at two points:** (1) Stage 3/4 association cost → owns OCCLUSION; (2) AFLink `score_pair()` (left pluggable by design) + face gallery → owns REENTRY.
- `DECISION` — **Keep the Hungarian solver.** It's optimal per-frame, not "greedy." Change the *cost* (add appearance) and the *gating* (decompose/scope before solving), not the optimizer. Reserve: SparseTrack pseudo-depth cascade (appearance-free) for dense scrums.
- `DECISION` — **ReID model: part-based sports ReID (PRTreID/BPBReID), inference-only.** Occlusion-robust by construction (per-region embeddings + visibility), sports-pretrained (in-domain), released weights. Ignore the team-affiliation head. *Not* Market-OSNet, *not* frozen foundation models, *not* CLIP ViT-B/16.
- `DECISION` — **Gating discipline:** motion proposes → appearance disambiguates among motion-plausible candidates only → weighted below confident motion → never frame-global, never override. Skip + **loudly log** appearance for crops <~96 px tall. (The old all-black↔black-socks error was primarily a gating failure.)
- `DECISION` — **Crop pipeline:** full-resolution frame (never downscaled), resize to the model's native aspect (256×128 / 384×128, **not** 224² square), gate by min box size with loud skip logging.
- `DECISION` — **Layer separation:** body ReID = intra-match short-term (locally discriminative, ~22 people); face gallery + jersey OCR = global long-term identity. The fixed gallery covers the long-term slot; the gap worth building is short-term association.
- `DECISION` — **max_age / lifecycle:** ghost coast tracks are **unacceptable** (phantom boxes create false temporal overlaps that poison the negative graph). Lifecycle goes appearance-gated / shorter, not long-coast-then-cleanup. (User-confirmed 2026-06-22.)
- `DECISION` — **Salvage from `bodyreid`:** keep only the **negative-graph** mutual-exclusion primitive (>3-frame overlap ⇒ can't share identity). Rebuild everything else.
- `DECISION` — **Homography stays on its own branch.** Do not merge into `reid`; the tracker and body crops have zero dependency on it. It is a separate (stats) workstream.

---

## 5. Cue verdicts (ReID)

| Cue | Verdict | Reason |
|---|---|---|
| Part-based sports ReID embedding (PRTreID/BPBReID) | **Primary** | Occlusion-robust, in-domain, inference-only |
| Single global embedding (OSNet / color-hist / CLIP-B/16) | **No (primary)** | Cross-domain collapse; no occlusion handling; color over-reliance |
| Face ReID | **Long-term booster only** | ~15–18 px face at p50 height; low recall; gallery anchor |
| Gait | **No** | Needs clean silhouettes/viewpoint/resolution this footage lacks |
| Pose / posture | **No (blocked)** | YOLO26-pose-L drops detections at ~58 px width |
| Jersey OCR | **Parked, long-term** | Match-specific identity cue, not short-term association |

---

## 6. Sequencing / priority stack

1. `P0` — In-tracker gated appearance (PRTreID) into Stage 3/4 cost → owns OCCLUSION (~28%).
2. `P0` — Appearance-augmented AFLink scorer + face-gallery reentry → owns REENTRY (~29%).
3. ~~`P1` — Crop pipeline (full-res, aspect-preserving, loud min-size skip) — gates both P0s.~~ → **DONE (2026-06-24).** Stage 2b producer built + GPU-validated. PRTreID primary backend, num_parts=1, embed_dim=256. 16,176 rows, 82.95% valid. Gated by `REID_EMBED_ENABLED`. Consumer (§3) not yet built — P0s remain blocked on the consumer, not the producer.
4. `P1` — Lifecycle/max_age change (kill ghost coasting; appearance-gated re-acquisition).
5. `P2` — Make ORB-GMC failure-returns loud (hygiene; low-impact — GMC is robust).
6. `P3` — Disambiguate the "Stage-5 chunk seam" tag (fwd/bwd merge seam vs video chunk).
7. `Parked` — Homography repair (separate branch): pitch-geometry calibration, possibly two-region/piecewise; pays stats + REENTRY + future ground-plane association.

`DECISION` — **Streamline (tracker/ReID) first.** Rationale: OCCLUSION (the largest bucket) is fixed by appearance and is **homography-independent**; world-coords would help the occlusion *association* ambiguity only if the homography were accurate at foot level — which is exactly what's broken — whereas appearance fixes the same ambiguity without depending on the homography at all. The homography is research-grade (two pinholes + wide-angle distortion + seam + broken undistortion) and must not block the high-value, low-risk, unblocked appearance work.

---

## 7. Open items

- `OPEN` — "Stage-5 chunk seam" tag (CHUNK_STITCH/GHOST, 11.7%): event log shows IDs like `#200025` emerging/vanishing in one frame; the `200000+` namespace smells like the **backward-pass track-ID offset** (fwd/bwd merge seam), not a temporal video chunk. One grep to confirm; fix differs (Stage-5 merge dedup vs chunk overlap).
- `OPEN` — Multi-chunk (N>1) RunPod fragmentation: untested.
- `OPEN` — Homography branch audit (read-only, offered): scope only — (1) is undistortion fixable via pitch-line correspondences vs blind fixed-coefficient undistort; (2) does the seam force a piecewise homography. De-risks without committing.
- `PROPOSITION` — DETECT_BATCH_SIZE appears unused (Stage 1 uses VRAM-driven `estimate_batch_size`); confirm on a GPU run.

---

## 8. Research-landscape reference (so it isn't lost)

Sports-MOT approach categories evaluated against constraints:

- **Image-plane Kalman+IoU (SORT family / BoostTrack++)** — incumbent; IoU-cost assumption is the contested-crossing weak point.
- **Expansion-IoU / Kalman-free (Deep-EIoU)** — discards Kalman, iterative box inflation; SOTA-tier on SportsMOT (77.2 HOTA) / SoccerNet (85.4 HOTA). Motion core fits; its deep-feature half degrades on small players.
- **Ground-plane / geometry-anchored (UCMCTrack)** — models motion on the ground plane, Mahalanobis cost; needs an accurate image→ground map (the broken homography). Structurally attractive eventually.
- **Scene-decomposition / depth-cascade (SparseTrack, PD-SORT)** — decomposes the dense/contested set by pseudo-depth before the Hungarian solve; appearance-free; the cleanest "alternative to one big Hungarian solve" for contested frames. **Reserve lever.**
- **Appearance/ReID-augmented (MixSort, BoT-SORT)** — adds visual similarity to association; the modality being adopted, via part-based ReID.
- **Learned association (GNN/transformer, SUSHI/SportsSUSHI, CTGMOT)** — mostly **no**: best variants depend on jersey/team-ID features (constraint violation) and training data + VRAM.
- **Offline global tracklet association (GTA)** — splitter (cut multi-identity tracklets) + connector (rejoin re-entries); canonical long-term + chunk-seam handling; maps to online-tracker → tracklet-pass → gallery.

Key external references:
- SportsMOT (ICCV 2023) — dataset; "similar yet distinguishable appearance," association is the bottleneck.
- Deep-EIoU (WACVW 2024) — Kalman-free ExpansionIoU + deep features for sports.
- SparseTrack (2023) — pseudo-depth depth-cascade matching for occlusion.
- UCMCTrack (AAAI 2024) — ground-plane motion, Mahalanobis association.
- GTA (2024) / GTATrack (SoccerTrack 2025) — global tracklet association.
- PRTreID / BPBReID (Somers et al.; SoccerNet GSR, CVPRW 2024) — part-based, occlusion-robust, sports ReID; team/role/identity multi-task (use identity head only).
- "Person Re-ID in 2025: Supervised, Self-Supervised, Language-Aligned" (MoiiAi, Jan 2026) — OSNet collapses cross-domain; frozen DINOv2/CLIP/SigLIP2 poor zero-shot for ReID; fine-tuned CLIP-ReID best cross-domain.

---

## 9. Stage 2b ReID embedding producer — build + validation (2026-06-24)

Implements §1 of `docs/REID_BUILD_SPEC.md`: a producer-only embedding precompute stage, gated by
`REID_EMBED_ENABLED` (default off), wired after Stage 2 / before Stage 3. No consumer (that is §3).
Maps to priority-stack item P1 "crop pipeline" — gates the two P0 appearance injections.
**GPU-validated 2026-06-24 on RunPod pod (A100-class, 51 GB).**

- `CORRECTION` — **num_parts = 1, embed_dim = 256**, not the 5-part / 512-dim assumed from generic
  BPBReID docs. The SoccerNet baseline is a single foreground-body embedding (`masks.parts_num=1`,
  `dim_reduce_output=256`, `learnable_attention_enabled=False`, `pooling='gwap'`). Probe-confirmed:
  `embeddings['parts']`→`(B,1,256)`, `visibility['parts']`→`(B,1)`, no NaN. Checkpoint: 120 epochs,
  rank1=73.5%, mAP=56.9%.
- `FINDING` — Architecture is read from the checkpoint's embedded yacs config (`ckpt['config']`),
  authoritative; state-dict key inspection is fallback. num_parts comes from
  `pixel_classifier.classifier.weight` (`shape[0]-1`), NOT `pixel_classifier.bn.weight` (a 1920-wide
  BN layer — false match).
- `FINDING` — forward() returns a tuple; `out[0]['parts']`=embeddings `[N,K,D]`,
  `out[1]['parts']`=visibility `[N,K]`. `PARTS='parts'` from `prtreid.utils.constants`. Identity/
  team/role heads discarded on load (expected, inference-only).
- `FINDING` — `pip install prtreid` (VlSomers v1.3.1, the package `soccernet/sn-gamestate` depends
  on) silently replaced CUDA torch with `torch 2.12.1+cpu`. Cascade fixed: torchvision→0.27.0+cpu;
  albumentations→1.3.1 (2.x dropped the `functional` export prtreid imports); patched
  `prtreid/utils/torchtools.py` with `weights_only=False` (torch 2.12 default flip).
- `FINDING` — Windows DLL trap: `import pandas` before `import torch` → `OSError WinError 1114`
  on `c10.dll` (MKL conflict). Fix: torch imported first in `stage_2b_embed.py`.
- `DECISION` — Crop preprocessing: direct resize (stretch) to 384×128, BGR→RGB, /255, ImageNet
  norm. FP16 only at the storage boundary (input stays float32). Min-crop gate 96px with loud skip
  accounting (82.95% pass at 16,176 kept detections). Output keyed `(frame_id, det_idx)`, uniqueness asserted, model freed +
  `empty_cache()` before return.
- `FINDING` — **§1 ACCEPTANCE fully validated (2026-06-24 run).** All 14 acceptance criteria pass:
  16,176 rows == nms_kept; embedding dim 256 × 1 part; 82.95% valid; zero NaN; unique keys;
  PRTreID primary backend loaded (not BPBReID fallback); VRAM peak 1.1 GB (cap 40 GB);
  model freed before Stage 3 (0.8 GB post-free); dim-mismatch assert present; no config literals.
  Previous `OPEN` for pod validation is **closed**.

---

## 10. Phase B — appearance separability (Session 17, 2026-06-24)

Antigravity `measure_phase_b.py` on `data/experiments/run 24-06-2026/` (PRTreID 1-part / 256-d embeddings). Embeddings keyed `(frame_id, det_idx)` joined to Stage-5 tracks by IoU (track rows carry no `det_idx`).

- `FINDING` (high conf; n=95 tracks / 11k pairs) — **B1: zero sustained mid-track swaps.** Intra-track consecutive cosine median 0.968, p5 0.904; the 2 sub-0.70 blips (tracks 35, 139) are isolated single-frame noise on otherwise-stable tracks (means 0.957 / 0.964). `DECISION` — do NOT build any in-tracker swap mechanism; **§3 contention-arbitration is CUT** (previously only demoted).
- `FINDING` (low conf; n=2) — **B2: appearance is a WEAK re-acquisition signal.** True-pair mean cosine 0.776 vs random 0.734 (heavy overlap; ROC-AUC 0.70 at n=2). Suggested floor ~0.75 as a **tiebreaker, NOT a hard gate**; motion stays dominant.
- `ISSUE (blocking)` — **the embed→track join is too lossy to measure B2.** Only **2 of 31** fragmentation events had both predecessor AND successor embeddings (IoU join: 82.8% match rate overall; Kalman box drift + 200001+ backward-orphans break it). The binding constraint is the join, not the embedding model. `DECISION` — fix by propagating `det_idx` through Stage 3/4 (spec **§8**), then re-run B2.
- `FINDING` (med; n=8, single episode) — **B3: contested-pair appearance margins ~0.01–0.03 cosine**, inside the frame-to-frame noise band (±~0.03). Appearance picked correct 6/8. `DECISION` — keep contention-arbitration demoted/cut; if ever promoted, require margins >> 0.03.
- `RESOLVED (owner-confirmed, session 18)` — **clip representativeness: `test_1.mp4` is CASUAL clothing** (the real deployment domain), NOT same-kit. `CORRECTION` — retires the Phase-B analyst's caveat #5 ("same-kit football, hardest case", weak B2 "expected") — that explanation is void. Implication: the weak B2 is now attributable to EITHER the broken join (n=2; most likely) OR a genuine 1-part limitation on representative footage — `§8` + the real baseline B2 disambiguates. Casual clothing is FAVOURABLE for full-body separation (Primer's "asset"), so the post-§8 1-part baseline may come in stronger than the crippled number suggests. It also makes `§9` Route 3 (own-footage tracklet pseudo-labels) cleaner — distinctive clothing → more separable pseudo-identities.
- `CORRECTION` — §6 priority-stack (§6 of this doc): contention-arbitration → **CUT** (was demoted); the appearance-AFLink §4 (lead) is now **gated** on the §8 join-fix + a real B2 + clip-representativeness; §7 loud-GMC and §5 neg-graph are the **buildable-now** (appearance-independent) items. Master resume-point: `docs/SESSION_HANDOFF.md`.
- `DECISION (owner-directed, session 18)` — **upgrade to a 5-part sports ReID model** (`REID_BUILD_SPEC.md §9`). RELAXES the locked inference-only constraint; supersedes the prior "do not chase 5-part now" decision. Verified: no released 5-part SPORTS checkpoint exists (only the 1-part `prtreid-soccernet-baseline.pth.tar`) → requires TRAINING (Route 1 PRTreID-native parts_num=5 on SoccerNet-GSR/Tracking; Route 2 BPBReID 5-part → SoccerNet-ReID 340k; Route 3 own-footage tracklet pseudo-labels + §5 neg-graph hard negatives). `§8` (det_idx join) is the shared eval prerequisite for ANY model; the post-§8 B2 on the 1-part = the baseline the 5-part must beat. `FLAG (high)` — Phase B's binding constraint was the JOIN, not the embedding, so the model-upgrade value is unconfirmed until the post-§8 baseline B2; the 5-part must show a margin over it before shipping.

---

## 11. §5 negative-graph consumer — decision (Session 20, 2026-06-26)

Context: Claude Code built+unit-tested the shared neg-graph primitive (session 19), then PAUSED at the Stage-5 wiring and wrote `docs/REID_S5_NEG_GRAPH_WRITEOFF.md`, surfacing an A/B/C choice. §7 loud-GMC shipped separately and is unaffected. Owner routed the A/B/C call to chat.

- `DECISION (P1)` — **Option A: the negative graph is consumed at §3 (in-tracker re-acq) and §4 (AFLink stitch) ONLY. Stage-5 fwd×bwd merge stays motion-only.** The shared `tracker/neg_graph.py` primitive is restored verbatim and wired to the §3/§4 consumers when those land; the Stage-5 hookup is dropped.
- `FINDING (blocking)` — Stage-4 is a FULL reverse re-tracking of every NMS detection (`stage_4_track_backward.py`: `range(max_frame,-1,-1)`, `+100000` id offset), not a gap-filler. A *correct* fwd↔bwd merge therefore pairs two views of the SAME player that **fully temporally overlap** (≫3 shared frames). Stage-5 only accepts such pairs (`_build_cost_matrix` `overlap_ratio ≥ MERGE_MIN_OVERLAP_RATIO` + `MERGE_IOU_THRESH`). A ">3 shared frames ⇒ mutually exclusive" edge would stamp cost=∞ on ~every correct merge candidate. Source: write-off §3 (a)/(b)/(c), corroborated by decision-log 2026-06-25T15:30.
- `CORRECTION (low)` — retires the §5 spec claim that the neg-graph has **three** consumers including "Stage-5 merge (prevent merging co-present tracks)." It has **two** (§3, §4). The Stage-5 clause was a category error: it conflated *cross-pass merge* (uniting two timelines of the same identity) with *same-namespace identity exclusion* (separating two identities in one timeline) — opposite operations. Every other placement in the spec already agrees: §3 BEHAVIOR.4, §4 BEHAVIOR.2 + §4 CONSTRAINTS ("two injection points only — NO appearance into Stage-5 merge"), and `SESSION_HANDOFF.md` §4 ("Stage-5 merge stays motion-only"). The bodyreid analog (`build_negative_graph` on canonicalized single-namespace tracks) confirms intent.
- `INFO` — Option B (spatial-aware Stage-5 guard: count co-presence only when boxes are spatially disjoint) rejected as largely redundant with `MERGE_IOU_THRESH` (Stage-5 already drops low-IoU pairs); adds a knob + a second IoU pass for marginal value. Option C (proceed literally) rejected: byte-identical only because default-off, but the enabled path prevents ~all merges.
- `INFO` — §7 loud-GMC confirmed shipped (smoke 3/3). The benign-startup (`prev_descriptors is None` on frame 2 of every pass) vs featureless-current split is correct: without it, every pass/chunk emits a spurious WARNING and defeats the loud-failure signal. Union of conditions identical ⇒ GMC math byte-identical. Not relitigated.
- Hand-back: Claude Code restores `tracker/neg_graph.py` verbatim from write-off §5, adds `NEG_GRAPH_ENABLED` (bool, False) + `NEG_GRAPH_MIN_OVERLAP` (int, 3 → strictly >3), and wires ONLY §4 (AFLink `score_pair` veto) when §4 is built — and §3 re-acq when it lands. Does NOT wire Stage-5.

---

## 12. §9 training route + §4 sequencing — decisions (Session 21, 2026-06-26)

Context: §5 primitive RESTORED + verified DORMANT (Antigravity 6/6 PASS, 2026-06-26T13:35; no live consumer, default-off byte-identical, §4 veto has NO blockers). B2 1-part baseline established (AUC 0.6606, true-pairs 0.8618, random 0.8143, suggested floor 0.92, 29/35 event coverage). Two routing calls were open: which §9 training route, and whether to wire the §4 neg-graph veto now or hold all of §4 for the 5-part model.

### 12.1 §9 training route

- `DECISION (P1, owner-gated)` — **Route 1: PRTreID native at `parts_num=5` on SoccerNet-GSR/Tracking.** Cleanest in-domain path: trains the part model directly in the sports domain on the HRNet-W32 backbone already on disk (Zenodo 10604211), discards team/role heads at inference as today, no pedestrian→sports domain-adaptation step. Drops into Stage 2b via config only (`REID_NUM_PARTS=5`, `REID_EMBED_DIM` per checkpoint) — no Stage 2b code change (the stage reads num_parts/embed_dim from the checkpoint config).
- `INFO` — Route 2 (BPBReID 5-part Occluded-Duke/Market → fine-tune SoccerNet-ReID 340k) = FALLBACK if Route 1's SoccerNet-Tracking→Torchreid auto-extraction or the `parts_num=5` yacs key proves problematic. Warm-starts from pedestrian domain; adds a domain-adaptation step. (See §13: a near-term A/B variant of this is now proposed as an interim probe.)
- `INFO` — Route 3 (own-footage tracklet pseudo-labels + §5 neg-graph hard negatives) stays AFTER 1/2 by design: pseudo-labels are produced by the tracker we are fixing (circular; tracker errors contaminate labels). Best domain match but must warm-start from a Route-1/2 checkpoint and be filtered by high-confidence tracklets + the neg-graph constraint. Not now.
- `DECISION` — **Ship gate:** the 5-part must BEAT the 1-part B2 on the post-§8, representative (casual) clip — **AUC > 0.6606 AND true-pair mean > 0.8618**, by a meaningful margin. Else the 1-part stays and the bottleneck is elsewhere.
- `FLAG (high) — OWNER GATE` — Route 1 requires a **RunPod RTX 6000 Ada training run** (SoccerNet-GSR/Tracking download + Torchreid-format extraction; hours of compute; 40GB working ceiling holds). Chat scopes the runbook; the owner authorizes the run. SoccerNet NDA/commercial-use stays PARKED, non-blocking; revisit at ship-readiness.

### 12.2 §4 sequencing

- `DECISION (P1)` — **Option (a): wire the §4 neg-graph veto NOW (model-independent); defer the appearance term + face gallery to after §9.** Geometric AFLink otherwise unchanged; `AFLINK_APP_ENABLED` stays False, only `NEG_GRAPH_ENABLED` exercised.
- `FINDING (Antigravity 2026-06-26T13:35)` — the veto needs NO model: pure temporal co-presence from Stage-5/6 `(track_id, frame_id)` rows (all present at Stage-6 input); call site is a 1-line pre-filter in `aflink.py::score_pair` (`if neg_graph.is_mutually_exclusive(a.track_id, b.track_id): return None`), no signature change, NO blockers. The appearance HALF needs the §9 model + a real floor — stays deferred.
- `DECISION (rationale)` — (a) over (b): (1) the veto is finished, zero-risk, default-off byte-identical — coupling it to the multi-week §9 workstream buys nothing; (2) standalone measurable guarantee (**no AFLink stitch unifies two tracklets co-present >NEG_GRAPH_MIN_OVERLAP frames**), countable via the loud vetoed-stitch log on `run 24-06-2026` independent of any embedding; (3) exercises the neg-graph consumer path now, de-risking §4b's appearance wiring later (same call site). Honest caveat: on clean motion-only AFLink the veto may fire rarely → standalone IDF1/HOTA delta could be ~0; the value is guarantee + path-exercise, not a headline metric.
- `DECISION` — **§4 splits:** §4a = neg-graph veto (NOW, this hand-back) · §4b = appearance term (`AFLINK_APP_SIM_FLOOR` ← real post-§9 B2 floor) + face-gallery reentry (BLOCKED on §9's best model; the 0.92 baseline floor is the 1-part number, NOT the ship floor). DECISIONS-LOCKED intact: Stage-5 stays motion-only; two injection points only; gating discipline unchanged.

---

## 13. num_parts=1 weight blocker + BPBReID interim probe (Session 22, 2026-06-26)

- `FINDING (blocking, P1)` — **the shipped PRTreID SoccerNet checkpoint is genuinely 1-part, CONFIRMED FROM ITS OWN CONFIG (not inferred).** The checkpoint's embedded yacs config reads: `model.bpbreid.backbone=hrnet32`, `dim_reduce_output=256` (⇒ embed_dim 256), `masks.parts_num=1`, `masks.parts_names=['id']`, `test_embeddings=['globl']` (global embedding only), `pooling=gwap`, `testing_binary_visibility_score=True`. So it is a single global-body vector — there is NO hidden 5-part collapsed to foreground (parts_num=1 + a single `'id'` part + globl-only test embedding all agree). This RETIRES the earlier open question "is it 5-part pooled to foreground?" — answer: no, it is architecturally 1-part end to end. The §9 premise ("the shipped model is 1-part; 5-part requires training") is therefore evidence-backed, not assumed.
- `FINDING` — the published PRTreID/sports weights are 1-part only; no released 5-part SPORTS checkpoint exists (consistent with §9 FACT 2026-06-24). 5-part sports = TRAIN (§9 Route 1). This is the standing blocker on §4b and on any part-based occlusion-robustness claim.
- `PROPOSITION (P2, interim probe — owner-raised)` — **BPBReID 5-part trained on Occluded-Duke (or Occluded-ReID), used as a near-term A/B variant against the 1-part baseline, BEFORE the §9 sports training run.** A released BPBReID Occluded-Duke 5-part checkpoint exists (pedestrian domain) — inference-only, no training needed to PROBE. Value: cheaply tests whether *part-decomposition itself* (visibility-weighted mutually-visible-part distance) lifts B2 separability on our footage, decoupled from the sports-domain question. If part-structure alone helps even out-of-domain, it de-risks §9 (confirms the architecture is the lever); if it does nothing, it warns that the sports-domain training (§9) is carrying all the weight and Route 1 must clear a higher bar.
  - `DESIGN` — run it as a third arm in the SAME post-§8 B2 harness: arm A = 1-part PRTreID sports (baseline, AUC 0.6606); arm B = BPBReID 5-part Occluded-Duke (pedestrian, out-of-domain); arm C (later) = §9 5-part sports. Same `(frame_id, src_det_idx)` key-join, same event set, same metric (AUC + true/random cosine).
  - `DESIGN` — **crop discipline is load-bearing for a fair test:** full-res aspect-preserving 256×128 (or the BPBReID Occluded-Duke native test transform — confirm pad-vs-stretch from its config, do NOT assume), min-height gate (loud skip <96px), ImageNet norm. A part model on bad crops fails for the wrong reason. Reuse Stage 2b's crop path; only the model + transform swap.
  - `DESIGN (owner-raised)` — **target the probe at the same-kit / similar-appearance association case specifically:** select B2 events where predecessor+successor are visually similar (e.g. same coarse clothing-color bucket or low 1-part cosine margin) and ask whether the 5-part part-decomposition separates them where the 1-part global vector could not. This is the exact failure the part model is theorized to fix; measuring it head-on is more informative than aggregate AUC.
  - `OPEN` — owner to confirm: run the BPBReID Occluded-Duke probe (arm B) before/parallel to the §9 sports run, or skip straight to §9? Probe is cheap (inference-only, no pod training) and decision-informative; recommendation is to run it. Does NOT gate §4a (model-independent) or the §9 owner-gate.
- `NOTE` — the probe does NOT change DECISIONS-LOCKED: still inference-only for any *shipped* model except the owner-directed §9 training; team/role heads discarded; gating discipline unchanged; no team-color grouping (the same-kit targeting uses clothing-color only to SELECT hard eval events, never as an association signal).

---

## 14. JERSEY_MODE — second-domain scoping (Session 24, 2026-06-26)

Context: owner requested a SECOND deployment domain — JERSEY GAMES (two kitted teams, goalies, sideline pedestrians) — where jersey-number OCR + jersey-aware upstream become available. Casual mode stays the default/primary build. Spec: `REID_BUILD_SPEC.md §10` (high-level; OCR detail PENDING owner footage answers). This entry holds the rationale + research landscape + the validation/upgrade findings from the same session.

### 14.1 Current-approach validation (casual domain)
- `FINDING` — architecture is correctly targeted + grounded: REENTRY 28.7% + OCCLUSION 27.7% (§1), OCCLUSION→in-tracker / REENTRY→AFLink+gallery split is right (AFLink can't un-swap a mid-track flip). Keeping BoostTrack++ is well-supported (GMC robust, B1 zero sustained swaps, Soft-BIoU≈ExpansionIoU). §8 join-fix was the correct prerequisite.
- `ISSUE (high)` — the CORE appearance premise is now weakly supported: post-§8 B2 1-part AUC 0.6606 ("positive but weak"), and the §13 probe shows part-decomposition adds ~nothing out-of-domain (arm B +0.011 noise-level; arm C regresses). §9 must clear a higher bar than first framed; real chance body-ReID stays weak even at 5-part sports. This is the strongest argument FOR jersey mode — in kitted games, number + team partition supply identity signal body-ReID has not proven on casual footage.
- `ISSUE (med)` — §4a is a structural no-op today (n_vetoed≡0 under the geometric scorer); zero measured benefit until §4b. Correct + verified; just don't count it as a live win.
- `OPEN` — REENTRY is partly the crop-window-over-static-panorama sweep (Primer); appearance is being asked to fix what is partly a parked-geometry artifact.

### 14.2 Speed upgrades (RTX 6000 Ada, 40GB ceiling) — ranked, all gated on a profile first
- `OPEN (P3)` — no established bottleneck in the docs; PROFILE one run before adopting any of these.
1. `SUGGESTION (P2)` multi-chunk N>1 fwd/bwd — top lever but untested + fragments identity at seams; sequence AFTER §4b stitches seams.
2. `PROPOSITION (P2)` Stage-2b decode reuse + bigger `REID_BATCH_SIZE` (peak VRAM was 1.1GB on a 48GB card — 32 is conservative); avoid a 2nd full decode pass.
3. `INFO (P3)` detector batch headroom (resolve the `DETECT_BATCH_SIZE`-dead unknown, PIPELINE_STATE §E/F).
4. `SUGGESTION (P3)` confirm detector FP16.
5. `SUGGESTION (P3)` IMG_SIZE sweep (1920→1536) — measure small-player recall delta first (p50 width ~58px is the tight dimension).

### 14.3 Accuracy upgrades (casual) — no reversal warranted
- `INFO` — rejections stand (Market-OSNet, frozen DINOv2/CLIP/SigLIP2, CLIP ViT-B/16, UCMCTrack, learned GNN/transformer assoc).
- `SUGGESTION (reserve, P2)` — **GTA-Link / split-and-merge tracklet refinement** (SoccerNet 2025 GSR winners use it; SportsSUSHI is the same group, already in §8). Adjacent to §4 AFLink, offline post-pass; evaluate after §4b. The one genuinely-new reserve lever. Keep BoostTrack++ as the online tracker.
- `SUGGESTION (reserve, P3)` — SparseTrack pseudo-depth cascade stays reserved (already named §4) for dense scrums if OCCLUSION stays noisy after §3.

### 14.4 Jersey research landscape (searched 2026-06-26; recency-checked)
- `FINDING (high)` — jersey numbers are LOW-RECALL/HIGH-PRECISION, like the face gallery: SoccerNet defines a `-1` no-number class; numbers visible on a small subset of a tracklet. Koshkina "General Framework" (CVPR 2024, public code `github.com/mkoshkina/jersey-number-pipeline`) = 87.4% TRACKLET-level soccer accuracy (broadcast res, post temporal aggregation over legible frames). On grassroots Pixellot zoom (p50 ~134px player height) the number region is plausibly in the ~15–18px-face brutal-recall regime. Scope = tracklet votes on a MINORITY of tracklets; emit `-1` freely; never per-frame.
- `FINDING (med)` — SoccerNet 2025 frontier = VLMs (Qwen2-VL-Instruct, LLaMA-3.2-Vision) for jersey/role/team as multimodal generation + tracklet majority-voting; heavyweight, offline-only. Deployable baseline = keyframe/legibility-gating → STR → temporal vote (Koshkina). Keyframe-ID module alone = +37.8% on domain-gap test sets (grassroots IS a domain gap).
- `FINDING` — SoccerNet team affiliation = kit-color clustering + cluster mean-x comparison; role = player/goalkeeper/referee/other head. Both directly reusable in JERSEY_MODE.

### 14.5 Jersey design decisions (detail in REID_BUILD_SPEC §10)
- `DECISION (P2)` — OCR placement = new gated **Stage 6.5 tracklet-level** jersey-vote pass (NOT upstream per-frame, NOT an in-tracker §3 term); reuses Stage 2b crop path; emits per-tracklet number/conf/votes. Koshkina baseline first, VLM as an A/B arm measured like the §13 probe.
- `DECISION (P2)` — jersey-aware upstream = three signals: (1) two-team partition as a HARD constraint (free hard negatives, feeds the EXISTING `NegativeGraph`, reuses verified §4a `is_mutually_exclusive` call site); (2) kit-color soft tiebreaker (optional); (3) goalie/referee/pedestrian role-filter. Number = long-term anchor; team/kit = grouping prior; neither overrides confident motion.
- `FINDING (high)` — number vs face gallery = COMPLEMENTARY (different failing frames). Face weights are commercial-license-blocked (AdaFace/InsightFace non-commercial, decision-log 2026-06-26T19:30) → in a commercial jersey deploy, NUMBER may be the only usable long-term anchor (priority P2→P1).
- `OPEN` — jersey mode likely REDUCES reliance on body-ReID in kitted games; decide whether §9's pod training is justified primarily for the CASUAL domain before authorizing it.
- `DECISION (blocking, P1)` — separation invariant: `JERSEY_MODE=False` ⇒ casual pipeline BYTE-IDENTICAL (SHA256 of `stage_9_final.parquet`, the §4a test). Master gate makes team/kit/OCR paths structurally unreachable (not zero-weighted); no shared mutable kit-color state; casual association code never reads a kit-color field.
- `DECISION (P2)` — sequencing: jersey = PARALLEL domain track, not in the §9-gated casual stack; team-partition + role-filter FIRST (cheap, model-independent, reuses neg-graph), OCR Stage 6.5 second (gated on §10.6 footage answers). Team-partition can land before §9.
- `QUESTION (blocking)` — §10.6 owner footage answers gate the OCR sub-spec: same Pixellot crop stream? back-only vs front+back numbers? rosters known (closed-set vs open-set)? always two teams? commercial deploy? Three answered by owner this session (write §10 high-level now; placement = Stage 6.5; priority = parallel/team-partition-first); the five footage specifics remain open.

`NOTE` — does NOT relitigate DECISIONS-LOCKED. Jersey mode ADDS a domain mode; casual architecture (BoostTrack++, two injection points, Stage-5 motion-only, §9 route, no casual team-color grouping) is unchanged.

---

## 15. Research synthesis + 3-phase restructure (Session 25, 2026-06-28)

Context: owner dispatched a wide research pass on the broader fragmentation/association target (the
Claude-Code-authored research prompt, carried with corrections). Findings + owner decisions below.
Reid-branch scope only — homography fixes are tracked in the homography repo's own docs (P2).

### 15.1 The restructure
- `DECISION (P0)` — **3-phase plan: P1 harden `reid` → P2 homography fixes (separate branch/scope) →
  P3 new fusion branch.** Current phase = P1. P1 checklist in SESSION_HANDOFF §8 + NEXT_STEPS
  P1-HARDENING rows.
- `DECISION (P0)` — **Invariant (a):** `reid` and `homography` stay isolated and independently
  hardened; NEITHER original branch merges into the other; the future **fusion** branch is a THIRD
  CONSUMER pulling from both. The old "never merge homography into reid" rule stays literally true
  (not superseded). One scope targets one branch only — no cross-branch reading in a single scope.
- `DECISION` — **homography UN-PARKED**, carried parallel to reid (audit already complete per
  04-decision-log 2026-06-27). Fixes (scale error, conditioning) are P2, separate scope.

### 15.2 Research findings (sourced; ROI-ranked)
- `FINDING (high)` — **Global tracklet association (GTA-Link, Sun et al. 2024) is the dominant
  literature lever**, plug-and-play post-processing: +9.15 HOTA (Connector) / +10.24 (Splitter+Connector)
  on SORT/SportsMOT — but the gain SHRINKS as the base tracker strengthens (only +3.83 on Deep-EIoU).
  Our BoostTrack++ is near the strong end → expect single-digit headroom.
- `CORRECTION (high)` — **GTA-Link's similarity metric is ReID-cosine — our dead signal for
  same-jersey.** Both Splitter (DBSCAN on OSNet cosine) and Connector (hierarchical clustering on same)
  inherit our at-chance embedding on kitted teammates. So GTA is the right ARCHITECTURE but its METRIC
  must be motion/world-coord for our jersey domain. Our AFLink already IS a Connector; the genuinely-new
  piece is a **Splitter** (cut multi-identity tracklets) which AFLink lacks — P3, motion/geometry metric.
- `CORRECTION (med)` — retire the earlier loose reading that AFLink/GSI could be "replaced by GTA."
  AFLink = Connector; GSI = Stage-8 smoothing; neither is swapped out. Named here so it doesn't linger.
- `FINDING (high)` — **Cross-domain (idtracker.ai / TRex, identical-animal tracking) reaches ~99.9%
  identity accuracy EXCLUDING crossings** — they solve identity AROUND crossings on clean frames, not
  THROUGH them; residual errors concentrate exactly at dense/repeated crossings. Transfer: spend the
  continuity budget on clean-frame survival + a motion/geometry bridge across the crossing, not on an
  embedding that reads identity during contested frames. Validates motion-dominant + our REENTRY/
  OCCLUSION framing. (Caveat: their "all-visible-and-separated" training segment is far easier with 8
  fish than 22 players.)
- `FINDING (high)` — **World-coordinate association cuts ID switches ~50% appearance-free** (graph-based
  soccer tracker; Basketball-SORT dropped BOTH IoU and ReID for court-plane Kalman; ice-hockey overhead
  projection disentangles occlusion). In pitch coords a never-moving player swept by the crop window
  never "left" → dissolves crop-window REENTRY at the root. **Reframes homography from stats-only to the
  TOP universal association lever.** Gated on an accurate homography (our known scale/conditioning gap)
  → needs your-footage validation. IMM-JHSE (joint camera-projection-in-track-state) is the elegant
  heavy variant; not near-term.
- `FINDING (med)` — **OC-SORT ORU/OCM = appearance-free re-association** validated on DanceTrack
  (similar-appearance). ORU re-updates the filter from the two real gap-endpoints instead of the drifted
  prediction → direct antidote to our `max_age=60` ghost-coast drift (the negative-graph poison). H4.
- `FINDING (med)` — **Detector small-object recall is the cheapest fragmentation source** (GTATrack winner
  used pseudo-labels to boost small/distant recall). Our median player 134×58px (width tight); `REID_MIN_BBOX_H=96`
  + `NMS_CONF_THRESH=0.35` may drop borderline dets → gaps. Measurement = H3.

### 15.3 ReID verdict + the new fragmentation issue
- `DECISION (high)` — **No further ReID investment for WITHIN-TEAM identity.** Session 24 proves it's
  signal-absence, not model-capacity (can't be trained out). §9's pod spend is justifiable (if at all)
  only for the CASUAL/distinct-appearance domain; its ship-bar now includes same-jersey separation, which
  the cross-domain evidence predicts it will fail. Within-team long-term ID = jersey-number OCR (§10).
- `DECISION` — **BPBReID-OccludedDuke retained as a confirmed ReID backend** for distinct-appearance /
  casual association (session 23 clean-label: AUC 1.0 on distinct-build same-kit players). Not vague,
  not a probe — a backend with a known scope boundary (NOT same-jersey teammates).
- `ISSUE (high)` — **fwd/bwd two-pass + Stage-5 merge leaves a high count of 200001+ orphans UNMERGED
  = a real ID-churn driver**, beyond the "expected ORPHAN_ID_START" framing of §11. The merge does not
  catch all backward-pass tracklets; the survivors inflate raw track count. `OPEN` — quantify by grep
  (200001+ ids surviving to `stage_9_final.parquet` on `run 24-06-2026`); **no number invented until
  measured** (evidence-gating). H2. Feeds the P3 question of whether two-pass+merge should yield to a
  single online pass + one global association pass.
- `PROPOSITION (P2)` — **§4b (AFLink appearance term) is GTA-Connector-equivalent and additive where ReID
  has signal.** Allowed in BOTH domains (owner call): casual leans on the BPBReID embedding term; jersey
  mode gets a **jersey head interacting with AFLink** (number-agreement feeding `score_pair`) where
  feasible. NOT a third injection point — the "two injection points only" lock holds (Stage 3/4 cost +
  AFLink). Backend = BPBReID-OccludedDuke. Stays PROPOSITION; §4b remains blocked on §9 best model + real
  floor. Honest risk: an appearance term on an at-chance signal can manufacture false stitches if the
  floor is set loose — floor-setting is load-bearing.

`NOTE` — does NOT relitigate DECISIONS-LOCKED: BoostTrack++ kept, two injection points only, Stage-5
motion-only, gating discipline, 40GB ceiling, config-driven, loud failure all intact. This section ADDS
the restructure + research-grounded priorities; it changes no live code.

---

## 16. Owner-eval outcomes + arm E + CAMELTrack proposition (Session 25 cont., 2026-07-02)

The session-25 6-arm bake-off + FIRST owner ground-truth eval landed. It corrects §15 and settles the
interim ReID arm. Reid-branch scope. Evidence files: `2026-06-28_session25_STEP0_owner_eval.md`,
`_H2_orphan_audit.md`, `_H3_recall_audit.md`, `2026-07-02_session25_handoff_chat_next.md`.

### 16.1 Corrections to §15
- `CORRECTION (high)` — **retires the §15 line "appearance is NOT a within-team identity signal —
  permanent."** Too blunt. Grounded split: **same-jersey teammates = at chance** (session-24 AUC
  0.43–0.50, stands); **casual / distinct clothing = STRONG** — owner eye-labels on 73 real-match
  re-acq events give 82–92% candidate-ID (arm A 82%, B 92%, C 89%, D 89%, E 92%, F 92%). The earlier
  "signal-absent on casual" rested on CORRUPTED geometric labels (geometric re-acq matched owner truth
  only 13/73 = 18%). Appearance IS a strong casual re-acq tiebreaker; it is NOT a within-team lever.
- `CORRECTION (high)` — **retires "single moving broadcast camera"** wherever it appears (incl.
  PIPELINE_ASSOCIATION_RESEARCH §0). The zoom is a DIGITAL CROP-WINDOW over a static stitched
  panorama. Matters for any tracker's motion cue (Kalman assumes real ego-motion; ours sees crop
  sweep). Corrected in that doc's tail this session.

### 16.2 Findings (owner-grounded)
- `FINDING (high)` — **the visibility head is domain-broken.** Vis-FREE (E/F 92%) beats vis-MASK
  (C/D 89%) by ~3 pts; pedestrian-trained vis head mis-masks ~58px football crops (L-feet masked 83%,
  implausible L/R asymmetry). Ignoring the vis head is correct on this domain.
- `FINDING (med)` — **part reweighting adds nothing.** Arm D (torso reweight) = C; arm F
  (cohort-discriminative) = E. Simplest part aggregation captures the signal.
- `FINDING (high)` — **fwd/bwd + Stage-5 merge = ~15% of FINAL ids are orphan survivors** (test1
  14.6% / test2 15.7% / casual 14.6%; structural, cross-clip stable). Dominant cause (~60%) =
  `overlap_below_ratio`: the merge gate that confirms continuity STRUCTURALLY REJECTS the
  re-acquisition case. ~25% = `iou_below_thresh` = box drift under camera motion (world-coord lever).
  ~7 orphans/run are LONG (>60 frames) = the costly ID-switches. `no_overlap=0` ⇒ genuine fragments,
  not spurious dets. `eligible_unmatched=4`/run = a concrete "should-have-merged" to inspect.
- `FINDING (high)` — **geometric re-acq alone is weak: 13/73 = 18%** owner-true. Headroom for BOTH
  better appearance AND better association.

### 16.3 Decision — interim ReID arm
- `DECISION (P1)` — **arm E (8-part Occluded-Duke, visibility-FREE, equal-weight cosine over parts) is
  the interim casual re-acq tiebreaker.** Chosen over the B/F 92% ties: reuses the on-disk 8-part
  checkpoint (no new weight), drops the proven-broken vis head, simpler than F. **INTERIM** until the
  owner's in-domain BPBReID retrain re-picks (re-run `score_labels.py` on the same owner labels then).
  Scope: CASUAL / distinct clothing ONLY — NOT same-jersey. Wire as the §4b casual re-acq consumer
  (`REID_BACKEND` variant, gated, casual domain, default-OFF, motion dominant): (1) ranking tiebreaker
  among motion-plausible candidates, AND (2) an absolute floor-gate whose threshold is **COMPUTED from
  `owner_labels.json`** (true-match vs NONE-case cosine separation on the 73+27 events) — not hardcoded
  (evidence-gating). The B2 floor is REAL from the owner labels; the corrupted geometric-label B2 (AUC
  0.6606) is retired. Metric = mean cosine over 8 part-embeddings, vis scores ignored (`E_()` in
  `scripts/probe_bpbreid/`). Re-derive the floor when the retrain lands.

### 16.4 Proposition — CAMELTrack as association-layer replacement
- `PROPOSITION (P1)` — **evaluate CAMELTrack (arXiv 2505.01257, TrackingLaboratory; same lab as
  BPBReID/PRTreID/TrackLab) as a learned replacement for the association+stitching layers (stages
  3–6), TESTED against the current BoostTrack++/AFLink stack — not adopted on faith.** Why it's the
  P1 candidate: (1) same ReID lineage → arm-E part-embeddings are a native cue, low integration
  friction; (2) online single learned pass targets the EXACT re-acquisition bucket (16.2) that the
  fwd/bwd-merge structurally rejects — DanceTrack +3.2% HOTA is a re-entry gain; (3) association head
  trains SEPARATELY from ReID in ~1 GPU-hour, so the owner's planned in-domain retrain feeds both;
  (4) authors independently confirm the same-jersey wall (81.8% SportsMOT mAP, attributed to shared
  kit) and CAMEL learns cue-weighting per-context rather than a fixed weight — aligns with the
  vis-head-is-broken finding. Use the `camel_bbox_app` variant, NOT keypoints (paper: keypoints
  DEGRADE SportsMOT on distant/noisy pose — matches our dropped YOLO-pose).
- `ISSUE (blocking) OPEN (P1)` — **license unconfirmed.** No LICENSE surfaced from search; SoccerNet-
  NDA / commercial-use concern is live (default ckpt trained on SportsMOT/PoseTrack/MOT17/DanceTrack;
  PRTreID lineage touches SoccerNet). Read the actual LICENSE + weight terms BEFORE adoption. Does not
  block the test.
- `OPEN` — **world-coord is NOT subsumed by CAMEL.** The `iou_below_thresh` orphan bucket (~25%) is
  camera-motion box drift, fixed by pitch-frame association, not by CAMEL's image-plane Kalman. F1
  (world-coord, fusion) remains the prize even if CAMEL wins. Both, not either.
- Test design + the fwd/bwd and ORB-GMC architecture questions are reserved in
  `docs/data/changes/2026-07-02_session25_handoff_chat_next.md §C` (NOTE session 26: the previously
  named `…CAMELTRACK_test_handoff.md` file does not exist on disk — §C is the actual content).

---

## 17. Session-26 strategic review — corrections, Q&A calls, new propositions (2026-07-02)

Context: owner dispatched a 3-repo strategic review (repo A reid · repo B `training_reid` dataset ·
repo C homography, read-only) plus five direct questions (Stage-5/one-pass, embedding cost, archi
certainty, offline-ness, intra-match ReID / Kalman / camera-comp). Full study + evidence:
`docs/data/changes/2026-07-02_session26_strategic_review.md`. Verdict: **(b) — architecture sound;
keep it; bounded structural changes; NO major change before the two scheduled evidence gates (C1
CAMELTrack test, zoom↔pano bridge inlier experiment) and the #8 retrain report.** This section is
the canonical WHY; the change doc holds detail.

### 17.1 Corrections (old claims retired)
- `CORRECTION (high)` — retires "the Stage-5 overlap-ratio gate is the DOMINANT cause of
  fragmentation." It dominates **ORPHANS** only (~60% of the ~15%-of-final-ids orphan slice, H2).
  The majority of fragmentation is **forward-namespace breakage** (~70–80 fwd fragments vs 14 orphan
  survivors on test1) → aggregate levers = detector recall (H3/R6) + connector re-acq (R1/R2).
- `CORRECTION (med)` — retires `PIPELINE_ASSOCIATION_RESEARCH.md §0` "~150× the ideal floor"
  (arithmetic wrong under either roster count: 96/14≈6.9×, 96/25≈3.8×). Roster count itself is
  inconsistent across repos → Q1.
- `CORRECTION (med)` — retires the NEXT_STEPS #8 ship gate "AUC>0.6606 & true>0.8618" (rests on the
  retired corrupted geometric labels). REBASED: `score_labels.py` accuracy > 92% AND
  `derive_app_floor.py` ROC-AUC > 0.937 on the same 73+27 owner events.
- `CORRECTION (low)` — repo-C `CHECKPOINT.md` (2026-06-15) is dead as a next-steps doc; the real
  ordered list is `AUDIT_homography_2026-06-26.md §7`. (Handoff note to the homography scope.)

### 17.2 Findings
- `FINDING (high)` — orphans are **genuine fragments** (H2 `no_overlap=0` on all runs): the bwd pass
  finds real segments; removing it relocates fragmentation, it does not remove it. The Stage-5 gate
  does its narrow job correctly; its re-acq rejects lack a competent consumer (geometric connector
  = 18% owner-true, stitches ~half the orphans). ⇒ fix belongs at the CONNECTOR, not Stage 5.
- `FINDING (high)` — repo-B **D016 category error** (its repo-B conclusion survives): unimodal
  GLOBAL distance histograms (max cos-dist ~0.35) ≠ no LOCAL ranking signal — the same occ-duke
  checkpoint scores 92% candidate-ID among ≤7 co-present candidates (owner eval). A learned
  association layer consumes appearance in the local regime ⇒ the C1 test is worth running
  PRE-retrain. D016 stands only for "CAMELTrack tracklets not needed for round-1 pseudo-labels."
- `FINDING (med)` — repo-A C1-gate was already answered in repo B: **D014 = CAMELTrack code +
  SportsMOT ckpt are Apache 2.0** (SportsMOT *dataset* academic terms matter only for shipping
  weights fine-tuned on it). Repo B also already built the subprocess integration
  (`training_reid/src/cameltrack_integration.py`, emits stage_9_final schema) → C1 integration
  cost ≈ 0; reuse it.
- `FINDING (med)` — B1 redundancy (median consecutive cosine 0.968) + the only live consumer being a
  track-level aggregate + §3 CUT ⇒ the all-detections Stage-2b producer is over-provisioned for its
  actual consumer. Basis for R4.

### 17.3 Issues
- `ISSUE (high)` — **LICENSE LANDMINE:** the W1 arm-E consumer runs on the Occluded-Duke checkpoint,
  which repo-B D002 classifies **CC BY-NC-SA 4.0 — never ship**. Default-OFF today so nothing is
  violated, but production-ON before the retrain replaces the ckpt would ship non-commercial
  weights. → **LG1 gate** (NEXT_STEPS): arm-E production-ON forbidden until the in-domain retrain
  checkpoint replaces occ-duke + floor re-derived. The retrain is the license unblock, not just the
  accuracy upgrade.
- `ISSUE (med)` — multi-person crops (12 BAD owner-eval events; repo-B spot-check clusters)
  contaminate both eval and retrain data; repo-B quality filters miss them. Add a multi-person-crop
  filter pre-export (repo-B handoff note) + port repo-B blur/truncation filters into the producer (R4).
- `ISSUE (med)` — cross-repo state-sync failures accumulating (stale handoff header, missing
  CAMELTRACK handoff file, license OPEN in A / closed in B, AGENTS.md-vs-D016 contradiction in B,
  14-vs-25 roster). → new **echo rule** in CLAUDE.md (any license/decision landed in one repo gets a
  same-session one-line echo into the other repo's blocker table).

### 17.4 Owner Q&A calls (this session)
- `PROPOSITION (P1)` — **Stage 5: no surgery, no appearance term** (session-20 lock holds). One
  stage per job: Stage 5 = continuous-segment unification (works); connector = re-acquisition
  (weak → R1/R2 fix it there). Orphans already flow to AFLink; make AFLink competent.
- `PROPOSITION (P2 = R5)` — one-pass vs two-pass settled by MEASUREMENT: forward-only ablation
  (skip stages 4/5, run 6→9, compare vs two-pass on owner labels + counts). C1 tests the
  "single learned pass + global association" architecture wholesale.
- `PROPOSITION (P2 = R4)` — embeddings: move to **Stage-5b tracklet-sampled producer** (K≈10
  quality-filtered crops incl. BOTH endpoints, keyed by track_id; ~10–50× cheaper; keep the
  all-detections 2b path config-selectable). Relaxes the locked "standalone Stage 2b producer"
  decision — named new evidence: B1 redundancy, consumer shape, §3 cut, owner cost constraint.
  Ship gate: `score_labels.py` ≈92% must hold on sampled aggregates.
- `INFO` — archi certainty: verdict (b) with two scheduled major-change triggers (C1; bridge
  experiment). No major change before they + the retrain report.
- `INFO` — pipeline is fully offline BY DESIGN — an asset (licenses bwd pass, AFLink, R4, future
  splitter). Q2 asks whether any near-live requirement exists; if yes, that is a real fork.
- `PROPOSITION (P1 = R1)` — **stabilized-coordinate stitching:** compose per-frame ORB-GMC affines
  into a virtual static-panorama frame (the footage is a PARALLAX-FREE digital crop ⇒ composition
  near-exact; drift bounded over ≤60-frame gaps) and run AFLink gating/scoring in stabilized
  coords. Dissolves the crop-window REENTRY reject + most of the `iou_below_thresh` orphan bucket.
  Kalman + GMC themselves are measured-fine (B1; §2 telemetry) — do NOT retune them.
- `PROPOSITION (P1 = R2, 👤)` — **appearance-led connector, CASUAL only:** owner eval inverted the
  cue-confidence ordering for casual re-acq (geometry 18% vs arm-E 92%); for ~140 offline tracklets
  a full pairwise appearance matrix is trivial; geometry's role = hard vetoes (neg-graph, temporal,
  gross distance). Amends the "appearance never proposes" clause of the gating doctrine — owner
  decision required; jersey domain explicitly excluded (session-24 at-chance stands).
- `PROPOSITION (P2 = R7)` — **exemplar-set track metric** (top-K quality crops per track; pair
  score = max / mean-of-top-k cosine over exemplar pairs) vs the current mean-of-means; CPU-cheap,
  scoreable on the 73 owner labels. (Untried — arm F was part-axis weighting, a different axis.)
- `PROPOSITION (P2 = R8)` — Kalman-in-stabilized-frame in-tracker, ONLY after R1 validates the frame.

### 17.5 Questions (owner)
- `QUESTION (med) — Q1`: true roster size on test_1/test_2 — ~14 (repo B) or ~25 (repo A §C)?
- `QUESTION (med) — Q2`: any near-live/streaming requirement on the roadmap?
- `QUESTION (blocking for repo-C P2 step 1) — Q3`: physically confirm true pitch dimensions (the
  ~24% "scale error" may partly be a wrong 32×20 assumption; audit flags a stray 9.14 m constant).

`NOTE` — DECISIONS-LOCKED unchanged. R2 and R4 are PROPOSITIONS that would amend two locks with
named new evidence; nothing changes until the owner confirms. New work rows mirrored in
`NEXT_STEPS.md` SESSION-26 table (R1–R8, LG1).

---

## 18. Session-27 confirmations — G1/G2 lock-amendments APPROVED, Q1/Q2 answered, hybrid-vs-veto call (2026-07-03)

- `DECISION (P1, owner-confirmed 2026-07-03)` — **G1 (=R2) appearance-led connector, CASUAL only, is
  APPROVED.** The gating doctrine is now formally **DOMAIN-SPLIT**: casual re-acquisition →
  appearance RANKS/PROPOSES (tracklet-level pairwise, floor-gated), geometry FORBIDS (neg-graph,
  temporal, distance gate); jersey domain + in-tracker association → motion-dominant, unchanged.
  Evidence that justified amending the "appearance never proposes" lock: owner eval geometry 18% vs
  arm-E 92% (§16/§17). Path: eval as X1 arm-4 → production wiring (`AFLINK_APP_LEAD_ENABLED`,
  default False) only on eval-pass.
- `DECISION (P2, owner-confirmed 2026-07-03)` — **G2 (=R4) Stage-5b tracklet-sampled embedding
  producer is APPROVED**, amending the "standalone Stage 2b producer" lock. `INFO (clarification
  recorded for the owner)` — 5b is a **PRODUCER slot**, not a consumer change: the consumer remains
  Stage-6 AFLink (and any future §3 via `REID_EMBED_MODE=all`); Stage-5 merge stays motion-only and
  untouched. Motivation: all-detections embedding is too slow (owner) + B1 redundancy 0.968 + the
  live consumer is a track-level aggregate. Acceptance: ≤2-pt `score_labels.py` drop vs full-2b.
- `FINDING (owner-supplied, 2026-07-03)` — **Q1 ANSWERED: test_1 roster = 14 players** (count varies
  per match). Fragmentation on test_1 = 96/14 ≈ **6.9×** the ideal floor. `CORRECTION (low)` —
  retires the "~25-player roster" figure in `2026-07-02_session25_handoff_chat_next.md §C`.
- `INFO` — **Q2: no near-live requirement known** → offline-by-design stands as the standing
  assumption; revisit only on an explicit product-direction change.
- `OPEN (blocks repo-C H2)` — **Q3: owner does not have the pitch dimensions.** Converted from
  question to ACTION: obtain via ClayGrounds venue tape-measure or build spec sheet; interim =
  satellite-map estimate with stated ± error. Logged in repo-C `NEXT_STEPS_P2.md`.
- `DECISION (P3, owner-approved)` — homography next-steps MIRRORED into repo C as
  `Homography\homography\NEXT_STEPS_P2.md` (supersedes stale CHECKPOINT.md there); execution +
  logging for H-items happens in that repo; echo rule applies both ways.
- `INFO` — **hybrid mixed-weight vs veto (owner question, answered):** fixed-λ blending
  (BoT-SORT-style `λ·motion + (1−λ)·appearance`) is rejected as the DESIGN for now — scale
  calibration + context-dependence: with an 18%-vs-92% cue asymmetry that flips by domain, any fixed
  λ lets the unreliable cue dilute the reliable one. The gate/rank/veto structure = **cue
  specialization** (each cue used only where measured-reliable), which dominates cue-averaging on
  current evidence. The PRINCIPLED mixed weight is learned per-context weighting = exactly X5
  (CAMELTrack). Per evidence-gating, the blend is still MEASURED, not argued away: **X1 arm-5 added
  = λ-swept mixed score** (λ·stabilized-geometry + (1−λ)·arm-E cosine, λ∈{0.1…0.9}) on the same 73
  owner labels; if some λ beats the gate structure, the design flips. `SUGGESTION (reserve)` —
  gap-conditioned appearance weighting inside G1 if arm-5 shows gap-dependence.

---

## 19. Truth-alignment: 92%/18%/96-track base verified; 17/112 scoreboard retired; H2 + B1 confirmed (2026-07-03)

Read-only reconciliation. No new proposals. Sources read directly:
`docs/data/changes/2026-06-28_session25_STEP0_owner_eval.md`,
`docs/data/changes/2026-06-28_session25_STEP0_armD_sampling.md`,
`docs/data/changes/2026-06-28_session25_H2_orphan_audit.md`,
`data/experiments/run 24-06-2026/phase_b_measurements/phase_b_findings.json`,
`data/experiments/run 24-06-2026/phase_b_measurements/b1_intra_track_summary.csv`.

### 19.1 92%/18% provenance — CONFIRMED, source identified

- `CONFIRMED` — **92% candidate-ID accuracy** is the arm-B/E/F top score from STEP0_owner_eval.md
  table: 67/73 owner-labelled real-match re-acquisition events, scored as TOP-pick == owner's pick.
  Arms B (5-part Duke vis-mask), E (8-part vis-FREE equal), and F (8-part vis-FREE discriminative)
  all score 67/73 = 92%. Source row: owner eye-labels via `label_tool.html` →
  `visual_inspect/owner_labels.json`; scorer `scripts/probe_bpbreid/score_labels.py`.

- `CONFIRMED` — **18% geometric hit-rate** is from the same 73-event owner-truth set:
  13/73 events where the geometric AFLink candidate matched the owner's pick. Source sentence
  (STEP0_owner_eval.md line 13): *"Geometric guess == owner's real match: only 13/73 (18%)"*.
  The file itself notes this is why the earlier "rank-1 17/112" was confounded.

- `CONFIRMED` — **base = 73 real-match events** (out of 112 geometric re-acq candidates:
  73 real-match + 27 NONE + 12 BAD). The 73 is the correct denominator for all arm accuracy claims.
  The 112 is the total geometric event pool; the 27 NONE + 12 BAD are explicitly excluded.

### 19.2 17/112 scoreboard — RETIRED PERMANENTLY as an arm-quality metric

- `CORRECTION (high)` — **the "rank-1 C: 17/112 / D: 17/112 / E: 18/112" figures (armD_sampling.md
  §Addendum table) are NOT arm performance numbers and must never be cited as such.** Source:
  armD_sampling.md line 73–78 (self-annotated): *"the descriptive rank-1 metric is CONFOUNDED,
  do not read it as arm quality."* The 112 geometric events include mis-paired events where the
  geometric predecessor→successor are verifiably different players (example shipped as
  `event_00_t9_t100.png`): arm correctly scores a distractor higher on a mis-paired event; that
  registers as a rank-1 failure under the geometric label, not an arm failure. The geometric
  labels matched owner truth on only 13/73 = 18% of real-match events — so 87/112 labels were
  wrong or inapplicable. The 17/112 metric was scored against those wrong labels.
- `DECISION (already recorded in §16, now evidence-linked)` — the only valid arm accuracy numbers
  are those from STEP0_owner_eval.md against the 73 owner-labelled real-match events: A=82%,
  B=92%, C=89%, D=89%, E=92%, F=92%. Those are the canonical figures; the 17/112 row is dead.

### 19.3 Phase-B B1 — CONFIRMED, minor phrasing precision added

Source: `phase_b_findings.json` (`b1_mid_track_swap` block) and `b1_intra_track_summary.csv`.

- `CONFIRMED` — **n=95 tracks** (JSON: `unique_tracks_joined: 95`; CSV has 95 data rows
  excluding two `n_embed_frames=1` degenerate tracks with no consecutive pairs). No discrepancy
  with §10 text.
- `CONFIRMED` — **11k pairs** (JSON: `n: 11018` for consecutive sim distribution). §10 says
  "11k pairs" — correct.
- `CONFIRMED` — **median consecutive cosine 0.968** (JSON `p50: 0.9683`; rounds to 0.968). ✓
- `CONFIRMED` — **p5 = 0.904** (JSON `p5: 0.9042`; rounds to 0.904). ✓
- `PRECISION (low)` — §10 says "mean 0.960" and §2 of SESSION_HANDOFF says "median 0.968"; the
  JSON shows `mean: 0.9603` and `p50: 0.9683`. Both figures appear in the source; no error.
- `CONFIRMED` — **two tracks crossing the sub-0.70 threshold**: JSON shows
  `"0.7": {"n_tracks_with_disc": 2, ...}`. CSV confirms track 35 (`min_consec_sim=0.6984`) and
  track 139 (`min_consec_sim=0.6531`). §10 says "tracks 35, 139" — confirmed exactly.
- `CONFIRMED` — **B1 verdict: zero sustained mid-track swaps** stands. Both sub-0.70 blips are
  isolated single-frame events on tracks with overall means 0.957 and 0.964 respectively (confirmed
  from CSV `mean_consec_sim` columns). The `DECISION — do NOT build any in-tracker swap mechanism`
  (§10, §3 CUT) is grounded in correct data.

### 19.4 H2 orphan audit — CONFIRMED, numbers verified from source

Source: `docs/data/changes/2026-06-28_session25_H2_orphan_audit.md`.

- `CONFIRMED` — **96 final tracks on test1_base** (H2 table: `final tracks: 96`). This matches
  the §16.2 + §17.1 uses of "96/14 ≈ 6.9×". The FINDINGS §17.1 CORRECTION retiring "~150× the
  ideal floor" used this 96/14 ratio; ratio is correct.
- `CONFIRMED` — **14 orphan survivors = 14.6% of final ids** (H2 table: `14/96 = 14.6%`).
  §16.2 text "~15% of FINAL ids are orphan-namespace survivors" is confirmed (test1=14.6%,
  test2=15.7%, casual=14.6%; cross-run stable).
- `CONFIRMED` — **dominant cause = `overlap_below_ratio` (~60% of orphans)**: H2 table shows
  test1: 19 overlap_below_ratio out of 31 stage-5 orphans = 61%. §16.2 "dominant cause (~60%)" is
  confirmed.
- `CONFIRMED` — **`iou_below_thresh` ~25%**: test1: 8/31 = 26%. §16.2 "~25% = iou_below_thresh"
  confirmed.
- `CONFIRMED` — **`no_overlap = 0` on all runs**: H2 table shows 0 for test1, test2, and casual.
  §17.2 "`no_overlap=0` on all runs: orphans are genuine fragments" confirmed.
- `CONFIRMED` — **~7 long orphans per run (>60 frames)**: H2 lifespan table: test1 histogram `60+`
  bucket = 7; test2 = 7; casual = 7. §16.2 "~7 orphans/run are LONG (>60 frames)" confirmed.
- `CONFIRMED` — **`eligible_unmatched = 4` per run** (H2 table). §16.2 "eligible_unmatched=4/run"
  confirmed.
- `CONFIRMED` — **22% stage-5 orphan-id share**: test1 31/139 = 22.3%, test2 25/109 = 22.9%,
  casual 32/140 = 22.9%. §16.2 "~15% of FINAL ids" refers to stage-9 survivors (14–16%); the
  stage-5 share (~22%) is a separate figure correctly omitted from §16 (which focuses on final ids).

### 19.5 Net alignment status

All named base numbers (92% arm accuracy, 18% geometric hit-rate, 73-event labelled set, 96 final
tracks, 14/14.6% orphan survivors, 22% stage-5 orphan ids, B1 track count 95/11k/median 0.968/p5
0.904/tracks 35+139) are confirmed directly from their source files. No invented numbers found. The
17/112 metric is the only item retired — it was flagged as confounded in its own source file and is
now permanently closed as an arm-quality claim.

---

## 20. Wave-1 results (X1 / V1 / B-sweep) — verdicts + re-ranking (2026-07-04)

Source reports (read in full this session): `2026-07-03_session27_X1_stabilized_eval.md`,
`2026-07-04_session27_V1_armE_oppoint.md`, `2026-07-03_session27_B_hygiene_sweep.md`.
Convergent headline: three independent lines establish that the dominant casual fragmentation mode
is **co-present look-alike fragment discrimination**, and **appearance is the lever** — geometry
(raw or stabilized) structurally cannot score it.

### 20.1 X1 — appearance-led connector wins decisively
- `FINDING (high)` — **arm-4b (appearance-led; geometry as veto via the generous stabilized-distance
  GATE only; NO co-presence / temporal-overlap vetoes; no blend) = 92% owner-label ranking, HARM=1,
  collapses 83→65 labelled IDs, abstains on all 27 NONE.** Beats geometric-raw (29%, HARM 14) and
  every other arm. Source: X1 §4.
- `CORRECTION (high)` — retires the **arm-4 LITERAL spec** (the version with neg-graph co-presence +
  temporal-overlap hard vetoes). X1 §3: those vetoes reject 35–42% of owner-TRUE casual matches
  (42% of true matches temporally OVERLAP the predecessor — they are co-present split/double-detection
  fragments, not clean after-the-fact gaps). arm-4b (veto-free) is the correct deployable form.
- `CORRECTION (med)` — retires **R1 (stabilized-coordinate stitching) as a casual-path P1 lever.**
  X1 §4: stabilized geometry = 18%, BELOW raw geometry's 29%. The ORB composition is sound and
  drift-robust (33px @ 60f gap; windowed vs full composition identical — X1 §5), but the binding limit
  is temporal co-presence, not pixel drift. R1 is NOT dead — reparked toward P3 world-coord fusion —
  but it is off the casual critical path. `DECISION` — do NOT prioritize `AFLINK_STAB_ENABLED` for the
  casual stitch layer.
- `FINDING (med)` — **hybrid loses to specialization.** X1 §6: the λ-blend is monotone — every gram
  of geometry weight lowers accuracy and raises HARM; best λ=0.1 (58/73, HARM 11) still trails pure
  appearance arm-4b (67/73, HARM 1). `CORRECTION (low)` — retires the "maybe a λ blend wins"
  hypothesis (mine, session 27); measured false. **Empirical answer to the owner's hybrid question:
  specialize on appearance for casual re-acq; geometry's role is veto, never a co-ranked term.**
- `FINDING` — `compute_affines.py`: ORB-GMC registered 1498/1500 frames, 0 failures, median 871
  inliers — empirically confirms the parallax-free static-panorama premise (independent of the arm
  verdict).
- `INFO` — arm-4b's single HARM = event 42, same-kit look-alike (cos 0.961) — consistent with the
  known jersey/same-kit at-chance caveat. Its 15 misses = 14 correct-match-below-floor (cos
  0.82–0.918, conservative abstain — fragmentation not harm) + 1 beyond the 250-frame GATE. This is
  the precision/recall dial (floor 0.9186 vs 0.8562), reconciled with V1 §2.

### 20.2 V1 — arm-E operating point + flip-ON (independent confirmation)
- `DECISION (P1)` — **`REID_APP_SIM_FLOOR = 0.9186` (Youden-J).** V1 spot-check: [0.8562,0.9186) band
  precision only 40% (2 TRUE / 3 FALSE); above-floor precision 84.6% (11/13). Range preserved: 0.8562
  remains the documented recall-lean alternative (converts X1's below-floor misses to merges at HARM
  cost) — a dial, not a discarded value.
- `FINDING (high)` — flip-ON measurement: floor 0.9186, 42 vetoes, **HARM=0** (≤1 acceptance PASS),
  1 BENEFIT, 96→108 final tracks, byte-identical OFF confirmed by sha256. `INFO` — the +12 tracks are
  the designed precision trade (false merges averted); book as ID-switch improvement, NOT
  fragmentation regression.

### 20.3 B-sweep — hygiene + the H2 orphan dump (independent confirmation)
- `FINDING` — B1–B9 landed byte-identical (by construction; `run.py` argparse defaults ← config,
  B2 owner-chosen export-only + loud resolved-config dump, B9 LG1 non-commercial warning wired,
  B3 dual model-path default removed, B7 left OPEN pending X2). `ISSUE (low)` — full hash-confirm
  byte-identity deferred to a pod re-run (local pass cannot produce it); loose end, not blocking.
- `FINDING (high)` — **B8 H2 `eligible_unmatched=4` dump independently corroborates X1**: all 4
  orphans' best partners temporally co-exist for ~100% of the orphan lifespan at 0.80–0.88 IoU —
  co-present fragments, structurally un-absorbable by Stage-5's 1:1 Hungarian. Resolution belongs to
  the connector (§4b appearance), NOT a Stage-5 retune. The **Stage-5-motion-only lock is
  re-confirmed by evidence** (not merely asserted this time).

### 20.4 LG1 — active, restated
- `ISSUE (blocking) · LG1` — arm-4b/arm-E run `bpbreid_occluded_duke_hrnet32.pth` (CC BY-NC-SA 4.0).
  All Wave-1 work is EVALUATION = compliant. The 92%/HARM-1 result creates ship pressure;
  production-ON stays FORBIDDEN until the #8 retrain replaces the checkpoint + floor re-derived.
  Default-OFF wiring is compliant. B9's startup warning enforces this loudly.

### 20.5 Net re-ranking (priorities are re-sortable when a bucket is quantified)
- PROMOTED → P1: **the arm-4b appearance-led connector BUILD** (session 27 W2 spec + CC prompt; owner-gated, default-OFF).
- DEMOTED → Parked/P3: **R1 stabilized-coords production wiring** (not the casual lever).
- RETIRED (hypotheses, named above): arm-4 literal veto spec; λ-blend; stabilized-geometry-as-recall-lever.
- UNCHANGED: X3 (now sharper — targets the below-floor misses), X4, X2/X5 runbooks, G2 (after X3), repo-C H3/H6, jersey/Q3 gated.

### 20.6 X3 — exemplar-set track metric (NEGATIVE; 2026-07-04)
- `FINDING` — on the shared 73-owner-label harness (`score_labels.py` construction reused verbatim;
  baseline re-proved 67/73=92%), **no exemplar-set variant beats the current all-frame mean-of-means.**
  `max_exemplar`/`topk_exemplar` = 48/73 (66%) at K=3,5 and 39/73 (53%) at K=10; a diagnostic
  `mean-of-top-K-quality-crops` = 48/73 (66%) at every K. Margins fall in lockstep. Substrate:
  `stage2b_arms_2026-06-28/test1`, arm C (occ-duke 8-part = arm E), 83 tracks (median 122 crops/track).
- `FINDING` — two separable mechanisms (the diagnostic pins them): (1) **volume denoising dominates** —
  averaging over ~122 frames is what carries arm-E's 92%; restricting to a handful of crops loses ~26
  pts *regardless of the pairing rule*. (2) **best-to-best (max/topk) adds a second harm that grows
  with K** (66%→53% at K=10) — maximizing over K×K crop pairs surfaces a distractor's lucky pose match.
  In this same-kit, at-chance-jersey domain **temporal averaging over volume IS the signal; pose
  diversity is noise, not information** — the hypothesis behind R7/X3 is refuted.
- `PROPOSITION (negative)` — do NOT add `REID_TRACK_METRIC=mean|max_exemplar|topk_exemplar`; no BUILD.
  R7/X3 "pluggable aggregate" closed. **G2's winning aggregate = the existing mean-of-means (no metric
  change).** Caveat handed to G2: all-frame 92% vs top-K-mean 66% ⇒ G2's ~10 sampled crops must retain
  enough VOLUME; its ≤2-pt acceptance is the real test of that. Report:
  `changes/2026-07-03_session27_X3_exemplar_metric.md`.

---

## 21. G1 arm-4b connector — BUILT, acceptance PENDING (2026-07-04)

Source: `changes/2026-07-04_session27_G1_armE_connector_build.md`, read in full.

- `FINDING (high)` — the arm-4b appearance-led connector is **wired into `stage_6_aflink.py::run()`
  as an additive, default-OFF pass** after the geometric AFLink. All six X1-proven constraints are
  honored in code (grep/signature-verified): appearance proposes ranked by arm-E cosine ≥ floor;
  geometry vetoes ONLY via the raw-pixel GATE; NO neg-graph/temporal veto in this consumer; NO
  λ-blend; NO stabilized-coord src wiring; JERSEY_MODE disables it. The two appearance consumers
  (V1 veto `REID_APP_CONSUMER_ENABLED`, G1 proposer `AFLINK_APP_LEAD_ENABLED`) share ONE embedding
  load and report effects separately (spec §5 anti-conflation honored).
- `INFO` — the config keys + `run_aflink_appearance_lead` + helpers already existed uncommitted on
  the branch but were **never called**; this build supplied the missing invocation + the 4
  resolved-config-dump entries. Track descriptors are rebuilt from the POST-geometric-relabel
  `out_df` so a merged track's aggregate covers all members; downstream Gates 1–5 run on the final df.
- `FINDING` — local verification done (SR-honest): both files parse; keys resolve
  (`AFLINK_APP_LEAD_ENABLED=False`, `REID_APP_SIM_FLOOR=0.9186`, `AFLINK_APP_STAB_GATE_PX=873.5`,
  `AFLINK_APP_MAX_GAP_FRAMES=60`); call-site/helper signatures match; magic-number grep clean; LG1
  warning moved into the shared appearance-on block (fires for the proposer). Default-OFF byte-identity
  verified BY CONSTRUCTION (both flags False ⇒ all appearance blocks skipped ⇒ `run_aflink` called
  as before).
- `ISSUE (blocking for "G1 done", not for progress) · P1` — **two acceptance criteria are PENDING
  because they need the labelled GPU substrate, which is Antigravity's verify job:** (a) default-OFF
  sha256 byte-identity on `run_armE_local_test`; (b) ON reproduces arm-4b (HARM ≤ 1, ≥55 correct
  merges, 27/27 NONE abstained, IDs collapse toward 65) + full-pipeline track count ON vs OFF reported
  SEPARATELY from V1's veto-only +12. Claude Code correctly STOPPED at these rather than fabricate
  numbers. **G1 is BUILT, not yet ACCEPTED.**
- `DECISION` — next action = Antigravity G1-acceptance verify (the two PENDING rows). No default flips
  until then; LG1 forbids production-ON regardless until the #8 retrain. After acceptance, NEXT_STEPS
  W2 gets the measured ON-state numbers.
- `INFO` — G2 (Stage-5b sampled producer) is now unblocked by X3 (aggregate = keep the mean, no metric
  change) but is sequenced AFTER G1 acceptance so the connector it feeds is verified first. G2's
  ~K-crop volume risk (§20.6 caveat) carried to its spec as a K-sweep question, not pre-decided.

---

## 22. G1 acceptance verify — C1 PASS / C2 FAIL; two-fix decision (2026-07-05)

Source: `changes/2026-07-04_session27_G1_acceptance_verify.md` (Antigravity), read in full; wiring
read from `src/exp_det_track/postprocess/aflink.py`.

### 22.1 Verdict
- `FINDING (high)` — **C1 (default-OFF byte-identity) PASS at data level.** File sha256 differed but
  that is a Parquet-metadata artifact; `DataFrame.equals()` after canonical sort is TRUE on stage_6
  and stage_9 (17991 rows, 108 tracks, track_confidence max-diff 0.0). The OFF hashes equal V1's
  veto-ON hashes — same baseline consumed. LG1 warning fires. Default-OFF invariant holds.
- `ISSUE (blocking) · P1` — **C2 (ON reproduces arm-4b) FAIL:** HARM=3 (bar ≤1), CORRECT=2 (bar
  ≥55), NONE 27/27 abstained (pass). 25 accepted stitches = 20 co-present (outside the strict-after
  harness) + 2 strict-after correct + 3 strict-after HARM.

### 22.2 Root cause (established at code level, not inferred)
- `FINDING (high)` — the wired proposer's `_app_within_gap` admits `gap ≤ max_gap` INCLUDING
  co-present (`gap ≤ 0`) pairs. Co-present fragments (same player, same time, two IDs) score ~0.99
  cosine vs ~0.93 for true re-acq, so the one-to-one Hungarian spends its budget on them first (20 of
  25) and never reaches the strict-after pairs the ≥55 bar counts. Same co-present merges create
  duplicate `(track_id, frame_id)` rows → Stage-8 GSI `reindex` crash (1820 dup pairs).
- `CORRECTION (high)` — retires the G1 build docstring claim "overlap is allowed here … X1 §3 (42% of
  true casual matches are co-present)." That MISREADS X1 §3: X1 established co-present pairs must not be
  VETOED (why arm-4b dropped the neg-graph/temporal vetoes) — it did NOT establish the connector should
  actively MERGE co-present pairs. arm-4b was scored strict-after (`gap>0`); co-present merging was
  never in the validated 92%/HARM-1. The build over-generalized "don't veto" into "merge."
- `CORRECTION (med)` — retires the acceptance report's Option-A one-liner `head_f0 > tail_f1` as
  stated: `run_aflink_appearance_lead` is UNORDERED (iterates i<j, assigns tail/head after eligibility
  by start-frame), so the guard must live in `_app_within_gap` as a strict-disjoint test independent of
  which tracklet is tail: reject unless `min_end < max_start AND 0 < (max_start − min_end) ≤ max_gap`.

### 22.3 Decisions
- `DECISION (P1)` — **Option A (owner-confirmed): strict re-acq only + Stage-8 dedup; co-present
  parked as P2.** Two independent fixes: **Fix 1** reformulate `_app_within_gap` to strict-disjoint
  (`0 < gap ≤ max_gap`), retire the "overlap allowed" docstring; **Fix 2** defensive dedup on
  `(track_id, frame_id)` (keep highest-conf, loud WARNING) before the GSI reindex in
  `stage_8_smooth.py` — independent hardening, correct regardless of Fix 1.
- `FINDING` — arm C vs E clarified (owner): **arm C = 8-part Occ-Duke WITH vis head; arm E = same
  checkpoint, vis head OFF (equal-weight parts).** Same weights, different inference-time pooling. So
  C2 using `test1_armC_occduke8` embeddings is NOT a cross-checkpoint eval. E≥C (92 vs 89) because the
  vis head is domain-broken at ~58px (§16/§20). `QUESTION (low)` — confirm the re-verify scores with
  equal-weight `mean_cosine` (arm-E aggregation), not vis-weighted pooling.
- `OPEN (P2)` — **co-present-fragment merging as its own connector lever, parked not discarded.** The
  20 co-present merges at ~0.99 cosine ARE the `overlap_below_ratio` orphan bucket (§20.3 / B8 H2
  dump) — real fragmentation appearance can fix. Needs its own design: a SEPARATE assignment budget
  (not the strict-after Hungarian it starved) + dedup-aware merging. Promote after G1 ships.
- `ISSUE (med) · P1` — the 3 within-scope HARM cases (events 79/63/59, cos 0.929–0.977) are NOT
  explained by the co-present scope; they must be re-checked specifically on the post-fix re-run. If
  they survive the guard, that is a real look-alike-precision gap in the production track-ID space
  (the X1 script harness avoided it by construction) → ship-bar conversation (HARM ≤ 2 or floor nudge),
  not an assumed-fixed.
- `INFO` — what already works (report §10): proposer fires (96→71, −25), LG1 warning fires, 27/27
  NONE abstained, floor gate active (1084 rejections), Stage-6 gates 1–5 pass, OFF neutral. The fix is
  narrow (scope + dedup), not a rebuild.
- `DECISION` — next action = the two-fix CC dispatch (Fix 1 aflink guard + Fix 2 Stage-8 dedup) →
  Antigravity re-runs `g1_acceptance_verify.py` → close C2. LG1 unchanged: production-ON still
  forbidden until #8 retrain. G2 remains sequenced after G1 acceptance.

---

## 23. G1 re-verify — C2 still FAIL; split root cause + two DECISIONs (2026-07-05)

Source: `changes/2026-07-05_session27_G1_reverify.md` (Antigravity), read in full.

### 23.1 Verdict
- `FINDING (high)` — the two fixes worked as specced: strict-disjoint guard eliminated all 20
  co-present merges (30→10 eligible); Stage-8 dedup no-op'd (n_dup=0, Fix 1 removed dups upstream), no
  crash; C1 PASS (DataFrame.equals TRUE); LG1 fires; arm-C/E QUESTION CLOSED (harness scores
  equal-weight `mean_cosine`, vis-free — `reid_appearance.py::mean_cosine`).
- `ISSUE (blocking) · P1` — **C2 still FAIL, and regressed: HARM 3→5, CORRECT stuck at 2** (bars ≤1 /
  ≥55). G1 NOT accepted.

### 23.2 Split root cause (the report slightly conflated these; they are two distinct problems)
- `CORRECTION (high)` — **retires the §5 acceptance bar "CORRECT ≥ 55, floor 0.9186" as written.** The
  re-verify §7 established both were derived on the X1 script's FIXED 73-event pair list, but the
  production proposer enumerates a DIFFERENT eligible set — only **10 pairs** clear
  `gap>0, ≤60f, ≤873.5px, ≥floor` in the real pipeline track-ID space. ≥55 was never reachable by this
  proposer regardless of quality (there aren't 55 eligible TRUE pairs). This was a **spec error (mine,
  §5 of the connector spec)** — the acceptance test measured the production proposer against a bar
  defined in a different evaluation space. The CONNECTOR is not retired; the mis-specced BAR is.
- `ISSUE (high) · P1` — the **5 HARM_WRONG_CANDIDATE cases (cos 0.925–0.977, all strictly-disjoint) are
  genuine, not a harness artifact.** Re-verify §5.3: events 79/63/59 survive the guard; events 13/56 are
  newly visible (freed budget); identity track-105 has ≥2 confusable fragments the proposer misfires
  on. This is the same-kit / look-alike precision gap the owner eval always flagged (arm-E's single X1
  HARM was a same-kit look-alike, §20.1), now at production scale. The floor cannot separate 0.97-cos
  look-alikes from 0.94-cos true re-acq — they overlap. **This is a MODEL-QUALITY limit, not a wiring
  bug — exactly what the #8 retrain targets.**
- `INFO` — keeping the range intact (not collapsing to one number): NONE abstention is PERFECT (27/27),
  zero NONE_HARM; all 5 HARM are wrong-CANDIDATE (picked wrong head for a real tail), not
  false-positive stitches of unrelated tracks. G1 correctly merged 10 tracks (96→86) with zero
  co-present errors. The connector WORKS; it is blocked on (a) a mis-specced test and (b) an interim
  checkpoint already known to be non-shippable.

### 23.3 Decisions (owner-confirmed 2026-07-05)
- `DECISION (P1)` — **re-scope the G1 acceptance harness to the PRODUCTION track-ID space.** Re-derive
  the eligible set + the operating floor in the proposer's own space; redefine CORRECT as a RATE over
  actually-eligible pairs (CORRECT/eligible), not the absolute ≥55. HARM stays a HARD bar. This is
  measurement repair, not goalpost-moving: only the mis-derived CORRECT count + floor are re-based to
  the correct space. Spec: `changes/2026-07-05_session27_G1_rescope_harness_SPEC.md`. Rejected
  (range-preserving): the report's "relax HARM to ≤5" and "nudge floor down" options — both ship MORE
  look-alike false merges into production track-IDs, the exact harm the gating discipline prevents.
- `DECISION (P1)` — **G1 production-ON ship gate = re-scoped-pass AND the #8 retrain.** G1 stays
  wired-but-default-OFF / interim, exactly like arm-E (`AFLINK_APP_LEAD_ENABLED=False`). No relaxed-bar
  ship now. The 5 HARM cases are a model limit the retrain replaces (LG1 already forbids production-ON
  on the CC BY-NC-SA checkpoint regardless — the two gates coincide).
- `INFO` — G2 (Stage-5b sampled producer) can proceed in PARALLEL: it depends on the connector being
  WIRED (it is), not on G1 acceptance being CLOSED. G1 default-OFF costs nothing and blocks nothing
  meanwhile.
- `DECISION` — next action = the re-scope harness spec → Antigravity re-derives + re-runs. Then the
  re-scoped precision/recall is the real read on interim arm-4b; final acceptance waits on the retrain.

---

## 24. G1 re-scope + visual HARM inspection — root cause OVERTURNED: gate-filtered + bad crops, NOT model look-alike limit (2026-07-05)

Source: `changes/2026-07-05_session27_G1_rescope_reverify.md` (Antigravity) + the HARM contact sheet
`data/experiments/run_g1_accept_c2_ON/harm_inspection.png`, both read/viewed this session; corroborated
by owner field-observation of prior runs.

### 24.1 The correction
- `CORRECTION (high)` — **retires §23.2's claim that the 5 HARM cases are a genuine same-kit
  look-alike MODEL-QUALITY limit.** The re-scope §4 shows the opposite: **all 5 true heads are NOT IN
  E (gate-filtered)** — every true head is far outside the proposer window (gap_true −88 to −391
  frames; dist_true 153–975px; window is gap≤60f, dist≤873.5px). The proposer never enumerated the
  right answer; it picked the best-scoring REACHABLE candidate, which was a look-alike. This is a
  **GATE/REACHABILITY problem, not a model-discrimination problem.** My §23.2 diagnosis was inferred
  from cosines without the reachability data; the contact sheet + §4 retire it.
- `FINDING (high)` — the cosines VINDICATE the model on these cases: cos(tail,chosen-wrong)
  0.925–0.977 vs cos(tail,true) 0.69–0.82. The model correctly rates the true head LOWER — because,
  per the crops, the true head is a different-looking view and the chosen wrong head genuinely
  resembles the tail crop more. The model is scoring the input it was handed correctly.

### 24.2 The real root cause (visible in the crops)
- `ISSUE (blocking · P1)` — **bad bounding boxes feed the embedder.** Contact-sheet tail crops are
  background-dominated / partial: Event 79 tail t122 is mostly grass + white line, player half out of
  frame; Event 59 tail t95 is ~50% turf; Event 56 crops are dark smears. arm-E's curated-X1 92% came
  from CLEAN crops; the production track-ID space includes Kalman-drift / edge / partial boxes whose
  embeddings are meaningless. **Upstream of the connector entirely.**
- `FINDING (high) — owner-corroborated` — owner reports prior runs showed crops that were **arms only,
  or two players sharing one box getting one embedding.** Combined with the contact sheet, the working
  conclusion is that **a large fraction of production crops are low-quality (background-dominated,
  partial, or multi-person).** NOT YET QUANTIFIED → see the OPEN audit below; this is the field
  observation + visual evidence, the number is pending.
- `FINDING (med)` — the same-kit colour-confusion story is only PARTLY the cause here. Event 63:
  tail+chosen both red, true is navy — model correctly scores navy low (0.68). Event 56: tail/chosen/
  true all dark — true (0.82) scores near-top but the poor tail crop tips it. `CORRECTION (med)` —
  retires "model can't distinguish non-different-colour shirts" as the dominant cause on these 5; the
  genuine same-kit weakness is real (§20.1, retrain target) but here it is secondary to bad crops +
  unreachable true heads. Do not over-attribute to the model.

### 24.3 Re-scoped numbers (production space)
- `FINDING` — §1–§3: |E|=168 pairs, 51 labelled, 42 TRUE; CORRECT_RATE at Youden-J = **0.286**
  (2/7 elig-true above floor); HARM=5. Floor sweep 0.85→0.97: lowering the floor does NOT help
  (HARM rises to 9, CORRECT stays 2) — because the bottleneck is reachability, not the floor. The old
  ≥55 bar was unreachable (only 42 TRUE pairs exist in E across all floors). Interactive sweep:
  `run_g1_accept_c2_ON/floor_sweep.html`.
- `INFO` — so "low accuracy" = strangled RECALL (gate window + garbage crops), not weak precision/
  discrimination.

### 24.4 Re-ranked levers (the G1 ship story changes)
- `CORRECTION (high)` — retires §23.3's framing that G1's blocker is "wait for the retrain to fix
  look-alike discrimination." The contact sheet shows the retrain is NOT what blocks these 5. Two
  nearer, cheaper levers come first:
- `PROPOSITION (P1)` — **(a) crop-quality + isolation gate on the PRODUCTION embed path:** reject
  background-dominated (low foreground-fill), edge-truncated, too-small, and multi-person crops before
  embedding. Port repo-B `extract_crops` blur/truncation/multi-person filters — the SAME gap flagged
  for G2 (§20.6 / R4), now shown to bite the LIVE connector. Highest-leverage fix the sheet points to;
  also cleans retrain data.
- `PROPOSITION (P1)` — **(b) reachability: the E-window is too tight.** True heads are 88–391 frames
  away but `AFLINK_MAX_GAP_FRAMES=60`. `QUESTION` — is 60f (2.4s) too short for how long players leave
  the crop window here? Needs a gap-length histogram (the exact thing §6 lifecycle / NEXT_STEPS #11
  was waiting on) — config/measurement question, not a model question.
- `INFO` — retrain (#8) still needed for the genuine same-kit case, but G1's ship gate is re-stated:
  **crop-quality gate + reachability-window review + retrain**, in that order of nearness.
- `OPEN (P1)` — **crop-quality audit (unquantified):** what fraction of production embed inputs are
  background-dominated / edge-truncated / multi-person? + gap-length histogram of true re-acq events.
  Both cheap, both MEASUREMENT-not-fix. These are the next dispatch; they tell us whether G1's real
  blocker is the window, the crops, or the model — before any more connector work.

### 24.5 Decisions
- `DECISION (P1)` — before more connector work, run the two audits (crop-quality + gap-length). Root
  cause must be measured, not inferred (§23 was inferred and wrong).
- `DECISION` — G1 stays wired default-OFF/interim; ship gate unchanged in KIND (still needs retrain +
  now also the crop gate) but the NEAREST blocker is crop quality, not the model. LG1 unchanged.

---

## 25. Sign-drop correction to §24.4(b) — the 5 HARM true heads are CO-PRESENT, not beyond-window; A1/A2 audit spec dispatched (2026-07-06, session 28)

Source: `2026-07-05_session27_G1_rescope_reverify.md §4` + decision-log tail (2026-07-05 AG entry),
re-read against §24. Owner confirmed the reframe 2026-07-06.

- `CORRECTION (high)` — **retires §24.4(b)'s motivating claim as written ("true heads are 88–391
  frames away but `AFLINK_MAX_GAP_FRAMES=60`") and the session-27 carry-over's "true re-acq heads
  are 88–391 frames away, outside the 60-frame window."** The rescope report records `gap_true` as
  **NEGATIVE for all 5 HARM cases (−88 to −391f)**: every true head temporally OVERLAPS its tail —
  co-present. They are excluded by the strict-disjoint condition (`0 < gap`, the deliberate §22
  Option-A decision), NOT by window length. Widening `AFLINK_MAX_GAP_FRAMES` would admit ZERO of
  the 5. The 5 HARM re-attribute to the **parked-P2 co-present merging lever** (§22.3 /
  NEXT_STEPS G1-copresent). §24's summary dropped the sign; §24.1's own table had it.
- `CORRECTION (low)` — NONE abstention in production space is **26/27** at the Youden floor
  (rescope §2), not the 27/27 carried in the session-27 handoff STATE line.
- `INFO` — NOT retired: (a) the gap-length audit itself — it stands on its own §6 lifecycle /
  NEXT_STEPS #11 grounds, now reframed as a two-part characterization (positive-gap histogram +
  co-present count); (b) §24.2's bad-crops root cause — unaffected by the sign, still the nearest
  G1 blocker; (c) §24.1's core overturn of §23.2 (gate-filtered, not model limit) — strengthened,
  the gate in question being strict-disjoint rather than window width.
- `OPEN (👤, carried from the AG decision-log entry)` — the owner judgment AG deferred is still
  open: are the 5 co-present HARM cases correctly out of strict-after scope (in which case HARM as
  currently scored partly mis-charges the strict-after proposer for the parked lever), or evidence
  to promote G1-copresent sooner? A2 part (ii) sizes the bucket to inform this.
- `DECISION (P1)` — audits dispatched per
  `docs/data/changes/2026-07-06_session28_AUDITS_cropquality_gapchar_SPEC.md`:
  **A1** crop-quality audit on the production embed inputs (`run_armE_local_test` population +
  the 51 labelled E-pairs; ported repo-B filters + NEW turf-fraction and geometric multi-person
  proxies; threshold sweeps; owner-judged contact sheets) → fills §24.2's UNQUANTIFIED cell as a
  range. **A2** two-part gap characterization on the 73 owner-TRUE pairs (positive-gap histogram
  vs the 60f window · co-present count sizing G1-copresent, 5-HARM re-attribution confirmed).
  Both scripts-only, measurement-not-fix, no src/config change, no default flips, LG1 untouched.
  Agent: Antigravity (CC-local fallback).

---

## 26. A1/A2 audit results — crop-quality quantified (multi-person 2.8–9.4%); co-present split 42/73; A2 part (i) censored → A3 dispatched (2026-07-06, session 28)

Source: `2026-07-06_session28_AUDITS_report.md` (Antigravity) + both audit scripts
(`a1_crop_quality_audit.py`, `a2_gap_characterization.py`) read in full this session; the A2
substrate scope was verified against `g1_rescope_harness.py::_enumerate_label_events` before recording.
Spec: `2026-07-06_session28_AUDITS_cropquality_gapchar_SPEC.md`. Owner confirmed the A3 dispatch.

### 26.1 A1 — crop quality (headline delivered, §24.2 UNQUANTIFIED cell filled)
- `FINDING (high · P1)` — **2.9–11.0% of production embed inputs are low-quality across the
  threshold sweep** (108 combos; full population 14,740 crops on `run_armE_local_test`, no subsample;
  0 missing-frame / bad-decode warnings). This is the range that fills §24.2's UNQUANTIFIED cell.
- `FINDING (high · P1)` — **the dominant low-quality category is multi-person overlap (2.8–9.4%)**,
  carried by CONTAINMENT (intersection/min-area ≥ 0.5 → 9.3%), not IoU (≥0.3 → 2.5%). A larger box
  swallowing ≥half a smaller box is exactly the "two-players-in-one-box" pattern owner-corroborated in
  §24.2. Blur (<0.03%) and frame-edge truncation (<1.7%) are negligible. The **crop-quality/isolation
  gate (§24.4a) is the evidence-motivated fix**; the multi-person geometric criterion is buildable now.
- `FINDING (med · P1) — background proxy is a NULL result, honestly flagged` — turf_frac max = 0.42
  (< the 0.5 proxy threshold) → 0% background-dominated at every threshold. AG correctly refused to
  assert whether this means "no background-dominated crops exist" or "HSV mask miscalibrated for this
  footage" and punted to `calibration_hsv_sheet.png`. `OPEN (👤)` — owner eyeballs that sheet; if the
  mask misses green pitch, the HSV range needs adjustment (a FINDING, not a within-audit tuning target).
- `INFO` — the §24.2 low cos(tail,true) values (0.68–0.82) remain consistent with garbage tail crops;
  A1 is unaffected by the §25 sign correction (bad-crop status is independent of gap sign). Owner
  acceptance surfaces still pending eyeball: `visual_inspect_multi_person.png`, `calibration_hsv_sheet.png`,
  `visual_inspect_random.png`.

### 26.2 A2 part (ii) — co-present split (clean; closes the §25 loop)
- `FINDING (high · P1)` — **42 / 73 owner-TRUE re-acq pairs (57.5%) are CO-PRESENT (gap_true ≤ 0);
  31 / 73 (42.5%) are strict-after (gap_true > 0).** More than half of all true fragmentation is
  co-present — the parked-P2 G1-copresent lever (§22.3), not window and not model. This is the more
  important of the two A2 numbers and it is uncensored (co-present is a property of the labelled pair
  itself, no envelope leakage).
- `FINDING (high · P1) — confirms §25` — **all 5 HARM events land in the co-present bucket:**
  ev79 −227f, ev63 −391f, ev13 −88f, ev59 −118f, ev56 −306f. Formally re-attributes the 5 HARM
  from the strict-after proposer to the co-present lever, as §25 predicted from the rescope table.

### 26.3 A2 part (i) — positive-gap histogram: CENSORED, demoted to suggestive-only
- `CORRECTION (high)` — **retires the audit report's §3 + §5 headline "window widening: motivated,
  61.3% of strict-after TRUE pairs exceed 60f."** The population is CENSORED and cannot carry that
  claim. `_enumerate_label_events` only builds pairs whose PROPOSER gap is `0 < gap ≤ 90f` and
  `dist ≤ 220px` (the label-harness envelope); `gap_true` is then measured to the owner's *true* head,
  which can leak past 90f (hence the 343f/435f tail). But any true re-acq whose nearest
  harness-surfaced pair was already beyond 90f/220px **never received an owner label at all**, so it is
  absent from the 31-pair population entirely. The audit script's own §2.3 CAUTION states exactly this,
  then the summary table promotes the conclusion as if the population were representative. It is not:
  an entry ticket of gap ≤ 90 cannot size how many true re-acqs live at gap 90–400+.
- `FINDING (med · P1) — what part (i) DOES license` — among labelled strict-after pairs (n=31),
  gap_true is right-skewed with p50=67f (just past the 60f cut), p75=90f, p90=343f, max=435f; all 31
  within the 873.5px gate. This is SUGGESTIVE that some real strict-after re-acqs exceed 60f — it is
  NOT a sizing of how many, and does not on its own motivate widening `AFLINK_MAX_GAP_FRAMES`.
  `OPEN (P1)` — the window question (§6 lifecycle / NEXT_STEPS #11) remains UNRESOLVED after A2.

### 26.4 Net lever re-ranking (differs from the audit report's own summary in one row)
- MOTIVATED by hard evidence: **(a) crop-quality/multi-person gate** (A1, 2.8–9.4% material) and
  **the G1-copresent lever sizing** (A2-ii, 57.5% of true fragmentation).
- UNDER-EVIDENCED by these audits: **(b) window widening** — A2 part (i)'s censored population cannot
  size it; the audit report's "motivated" verdict is retired per §26.3.
- UNCHANGED: **(c) #8 retrain** — same-kit lever + LG1 unblock, independent of these audits.

### 26.5 Decisions
- `DECISION (P1, owner-confirmed 2026-07-06)` — **A3 uncensored gap audit dispatched** to fill the
  §26.3 gap: enumerate ALL strict-after track-pair gaps directly from raw track spans
  (`stage_5_tracks_merged.parquet`, the `h2_orphan_audit.py` substrate) with NO owner-label envelope
  and NO proposer gap/dist gate, to characterize the true right-tail of re-acq gap lengths and size
  how many real re-acqs live beyond 60f. Scripts-only, measurement-not-fix. Spec:
  `2026-07-06_session28_A3_uncensored_gap_audit_SPEC.md`. Only A3 answers whether widening the window
  is warranted; until it lands, window widening stays UNDER-EVIDENCED (not rejected).
- `DECISION` — A1's headline is accepted as delivered; the crop-quality/multi-person gate is the
  evidence-motivated near fix but is NOT built yet (measurement-before-fix holds; owner eyeballs the
  contact sheets first, and the background-proxy null needs the owner's calibration verdict). G1 stays
  wired default-OFF/interim; LG1 unchanged.
- `OPEN (👤, carried from §25)` — the co-present HARM re-attribution judgment (correctly out of
  strict-after scope vs promote G1-copresent sooner) is now sized by A2-ii (57.5%) but still awaits the
  owner's call.

---

## 27. A3 uncensored gap audit results — near >60f mass is real (~90%) but concentrated at ~350f; fix (b) UNDER-CONDITIONED not greenlit (2026-07-06, session 28)

Source: `2026-07-06_session28_AUDITS_report.md §A3` (Antigravity; 3 clips), read in full this session.
Owner delegated the fix-(b) recording call to chat 2026-07-06.

### 27.1 Result (uncensored — replaces the censored A2 part (i))
- `FINDING (high · P1)` — across all 3 clips (test1/test2/24-06), **~90% of NEAR strict-after
  candidate pairs have gap > 60f** (90.1% / 89.4% / 90.1%), stable. But the mass is concentrated in
  the **>240f band (62–66%)**, NOT the 60–120f band (~9%); p50 ≈ 350f, p90 ≈ 900f, max ≈ 1470f. This
  is uncensored (raw `stage_5_tracks_merged.parquet` spans, no 90f label envelope, no proposer gate)
  and is the number A2 part (i) could not produce.
- `CORRECTION (med)` — **retires the A2-report reading "widen to 90f captures the modal cluster"
  (report §2.3 / §3 row b).** A3 shows the modal candidate strict-after gap is ~350f, an order of
  magnitude past the current 60f window; widening to 90f would capture almost none of the tail.
  Capturing it means widening to 300–400f — the maximum false-merge surface.

### 27.2 Honest limit (why ~90% is a CEILING, not a recall estimate)
- `INFO` — A3 measures a CANDIDATE distribution (A ends before B starts, near ≤873.5px), NOT a
  true-re-acq distribution. Two multipliers pull the real opportunity down, both stated in A3.0/A3.5:
  (1) only 42.5% of labelled true re-acqs are strict-after at all (A2-ii — the rest are co-present,
  untouchable by any window); (2) of near strict-after candidate pairs, the same-player vs
  two-different-players-sequential-and-nearby fraction is UNMEASURED. So: **direction confirmed,
  magnitude confirmed, recoverability unknown.**

### 27.3 Decision on fix (b) — window widening (chat call, owner-delegated)
- `DECISION (P1)` — **fix (b) is UNDER-CONDITIONED, not greenlit, not retired.** A3 confirms real
  strict-after mass beyond 60f (do not retire on the missing same-player multiplier — that is the
  §24→§25 inference error inverted), but the mass sits at ~350f where false-merge risk is highest and
  A3 cannot separate same-player from different-player (do not greenlit on a candidate distribution).
  Fix (b) is now correctly LAST among the connector levers, behind an explicit gate.
- `DECISION (P1) — the gate on fix (b)` — the only thing that converts A3's ceiling into a recall
  number is the **same-player rate inside the NEAR, >240f band**. That is a LABELLING ask (owner
  adjudicates a sample of those candidate pairs), NOT another geometry pass. If that rate is high →
  widening is justified and the sample says how wide; if low → fix (b) dies with evidence. Proposed as
  a future dispatch (A4-samplelabel), P2, not urgent, not a fix.

### 27.4 §24.5 measurement program COMPLETE — final lever ranking
All three root-cause measurements (A1 crop quality · A2 gap character · A3 uncensored gap) are done.
The fix-selection conversation is now fully evidence-backed:
1. **(a) crop-quality / multi-person gate** — the ONE hard-motivated near fix (A1: 9% multi-person
   via containment). Buildable now; owner eyeballs the two contact sheets first (§26.1).
2. **G1-copresent** — the LARGEST sized population (A2-ii: 57.5% of true fragmentation) but needs its
   own assignment budget + dedup-aware merging (§22.3). Promote after (a).
3. **(b) window widening** — UNDER-CONDITIONED (§27.3); behind the same-player-rate labelling gate.
4. **(c) #8 retrain** — independent same-kit lever + LG1 unblock; unchanged by any audit.
- `INFO (housekeeping)` — the §A3 section is duplicated verbatim in the report file; flagged to owner,
  de-dup pending owner go (numbers unaffected).

---

## 28. Owner eyeball of the A1 contact sheets — multi-person flag CONFIRMED real; HSV background result is a PROXY FAILURE not a null; crop-gate (multi-person) + HSV recal dispatched in parallel (2026-07-06, session 28)

Source: owner inspection of `visual_inspect_multi_person.png` + `calibration_hsv_sheet.png`
(`data/experiments/audit_2026-07-06/`), 2026-07-06. Resolves the §26.1 OPEN.

### 28.1 Multi-person — CONFIRMED (the gate is genuinely motivated)
- `FINDING (high · P1)` — owner confirms the multi-person flag catches REAL two-players-in-one-box
  cases, not mere edge-clipping. Evidence on the sheet: `iou_max=0` tiles are correctly single-person
  (classifier not trigger-happy); flagged tiles (iou 0.33–0.40 + containment) genuinely contain a
  second body — red+grey shirt pairs, goalpost-occlusion, background torso fully inside the box. A1's
  2.8–9.4% is a TRUE low-quality fraction feeding the embedder. The multi-person criterion
  (geometric, containment-led) is buildable now with no model.

### 28.2 HSV background — the 0% is a PROXY FAILURE (interpretation (a)), NOT measured-zero
- `CORRECTION (med)` — **retires §26.1's provisional reading of the background result as a clean null.**
  Owner inspection resolves §26.1's OPEN toward interpretation (a): the HSV mask is UNDER-CALIBRATED
  for this footage. Tell: the neon-yellow-tee player (top-left, turf=0.23) lights up green ON THE
  SHIRT — the mask catches fluoro kit, not turf — while genuinely background-heavy crops read
  turf=0.05–0.15, far below the 0.5 threshold. The mask simultaneously false-positives on neon kit
  and false-negatives on actual pitch (floodlit night, washed greens, fluoro-kit collision with the
  mask band).
- `FINDING (med · P1)` — **background-dominance is currently UNMEASURED, not measured-zero.** The A1
  "0% background at all thresholds" cell must NOT be read as "no background-dominated crops / no gate
  needed." Its true value is pending an HSV recalibration.

### 28.3 Decisions (owner-confirmed 2026-07-06)
- `DECISION (P1)` — **build the crop-quality gate on the MULTI-PERSON criterion now** (containment-led
  geometric flag + the repo-B blur/truncation/min-size filters that A1 already ported). Background is
  NOT a gate criterion yet — left as a hook, added only if 28.4 measures a material fraction. Gate is a
  NEW producer-path filter, config-gated, default-OFF byte-identical (the §4a discipline). Spec:
  `2026-07-06_session28_CROPGATE_BUILD_SPEC.md`.
- `DECISION (P1)` — **dispatch the HSV recalibration in PARALLEL** (independent: one is a build against
  a settled criterion, one is a measurement to settle a second). Tighten the HSV band to exclude
  fluoro-green kit, re-run the ~20-crop calibration until the overlay tracks actual turf, re-measure
  the real background-dominated fraction. MEASUREMENT-only, no gate wiring. Spec:
  `2026-07-06_session28_HSV_recal_SPEC.md`. Result feeds back to 28.2 and decides whether the gate
  gains a background arm.
- `INFO` — rationale for parallel over sequential: multi-person is measured/visible/9% (certain win);
  background is unmeasured and may be small once the mask is fixed. Building the certain fix now avoids
  blocking a known win on an unknown one; the recal lands in time to inform the gate's background arm.
- The crop-gate remains measurement-before-fix-clean: it is the FIRST actual FIX built in the G1 line,
  motivated by A1 + owner eyeball, and stays default-OFF until an ON eval (future) proves it recovers
  embed quality without harming track metrics. LG1 unaffected (crop quality is upstream of the
  licensed checkpoint). G1 production-ON still blocked (G1-shipgate).

### 28.4 Crop-gate BUILT (Claude Code) — seam correction confirmed, C2 reproduces A1 (2026-07-06)
- `DECISION (CORRECTION, blocking→retired)` — the spec's "producer-path ONLY" clause was RETIRED
  mid-build (owner): Stage 2b is keyed `(frame_id, det_idx)` with NO `track_id` (confirmed in its
  docstring), so a per-track min-kept floor is physically impossible there. Built across the seam
  (Option B): **Stage 2b MEASURES** per-crop flags into 6 additive columns (ON only); **Stage 6
  `build_track_appearance` DROPS + applies the per-track X3 floor**, extending the `n_dets_gated`/abstain
  logic already in that function.
- `INFO (deviation, sound)` — a NEW module `postprocess/crop_gate.py` was added (torch-free cv2+numpy)
  rather than inlining helpers in Stage 2b. This is correct, not a fork: torch-free means the SAME
  shipped function is exercised by the GPU-less smoke AND importable by the numpy-only consumer — the
  single-source guarantee SR-BUILD4 wanted. Geometry ported from `a1_crop_quality_audit.py` (same
  provenance), so the gate flags the SAME crops A1 measured.
- `FINDING (high · P1)` — **C2 reproduces A1: gate multi_person = 9.244% vs A1's 2.8–9.4% band**
  (denominator 13,414 ≈ A1's 13,418), blur/trunc/min-size negligible — A1's category profile exactly.
  X3 floor handled: 21/110 tracks hit the min-kept fallback, no track starved below the floor;
  per-track before→after volume reported. Both C1 checks split cleanly (Stage-2b additive-columns
  byte-identity + Stage-6 `crop_gate=None` identity), smoke ALL PASS locally.
- `DECISION` — status: **BUILT, default-OFF**. Remaining verification is Antigravity's:
  **C1a** definitive (Stage-2b OFF pod re-run + SHA256 vs pre-change parquet — needs GPU),
  **C2** ON producer run confirming the 6 columns on the pod. **C3** (score_labels/HARM with gate ON)
  is the real quality payoff — a SEPARATE future eval dispatch, NOT a blocker. No default flipped;
  G1-shipgate + LG1 still gate production-ON. Build report:
  `2026-07-06_session28_CROPGATE_build.md`.

### 28.5 Owner eyeball of both sheets — multi-person CONFIRMED; HSV is architecturally unfixable by a fixed mask → adaptive per-game sampler proposed (2026-07-07)

Source: owner inspection of `calibration_hsv_sheet_v2.png` + `visual_inspect_multi_person.png`, recorded
in the audit report §OWN-1–§OWN-5. This resolves the HSV workstream and the last A1 OPEN.

- `FINDING (high · P1) — multi-person CONFIRMED REAL (§OWN-2)` — every crop in the multi-person sheet
  visibly contains 2+ distinct player bodies. The containment≥0.5 criterion is a genuine true-positive
  population; the 9.4% is real. The crop-gate multi-person arm (already BUILT, §28.4) is justified by
  direct visual confirmation, not just the geometric proxy.
- `FINDING (med · P1) — a fixed HSV mask CANNOT separate neon kit from turf (§OWN-1)` — owner saw the
  v2 overlay still painting neon/lime jerseys. Root cause is architectural, not tuning: neon-lime kit
  (H≈30–50, S≈150–200, V≈180–240) is ADJACENT IN HSV SPACE to muted grass (H≈25–55, S≈40–140,
  V≈50–185). No rectangular HSV box separates them without cutting real turf. No further constant
  tightening resolves it.
- `CORRECTION (med) — reconciling §A1-recal.6 vs §OWN-1` — the automated pass concluded "TRUE NULL,
  0.3% background, confirmed" (§A1-recal.6); the owner eyeball concluded "PARTIAL FAIL, proxy not
  trusted" (§OWN-1). **Owner read supersedes.** Reconciled position: the background FRACTION is probably
  near-null (neon shirt blobs are small vs crop area), but the v2 PROXY is not clean enough to CERTIFY
  the null. So "background-dominance is measured-rare" is NOT established — it is UNCERTAIN, pending a
  trustworthy mask. Do not cite the "TRUE NULL confirmed" line.
- `DECISION (med · P1) — crop-gate background arm STAYS OFF, for the corrected reason` — the stubbed
  `REID_CROP_GATE_BACKGROUND_ENABLED` hook stays off NOT because background is proven rare, but because
  the current proxy can't prove anything and the replacement isn't built. Unchanged outcome, corrected
  rationale.
- `PROPOSITION (med · P1) — adaptive per-game turf sampler (§OWN-3), owner-recommended` — replace the
  fixed HSV mask with per-game measurement: sample turf pixels from field-boundary regions (frame
  corners / near touchline) in the first ~10 frames, compute median H/S/V, build the mask tightly
  around the measured values (S capped near median+40 so neon kit at S≈190 auto-excludes). Store a
  `game_turf_profile` JSON per video. Variants (auto-corner-sample / eyedropper UI / per-stadium cache)
  trade owner input for accuracy. New `scripts/probe_bpbreid/sample_turf_profile.py` +
  `_build_turf_mask_adaptive()` replacing `_build_turf_mask_v2()` in `crop_gate.py`. STATUS: PROPOSED,
  NOT built — gated behind the crop-gate pod verify (C1a/C2) so it doesn't collide with the in-flight
  gate. This is a measurement/producer-side change; its own spec + verify when promoted.
- `STATUS UPDATE (2026-07-07) — the §OWN-3 sampler is BUILT (additive, CPU-only)` — spec
  `2026-07-07_session28_adaptive_turf_SPEC.md`; build report `2026-07-07_session28_adaptive_turf_build.md`.
  `sample_turf_profile.py` + `_build_turf_mask_adaptive()` added to `crop_gate.py` (ADDITIVE — v2 path
  untouched, background arm still stubbed, no default flipped, LG1 untouched; smoke C1a/C1b byte-identity
  PASS). Two results:
  - `FINDING (med · P1) — the auto-boundary sampler is UNTRUSTWORTHY on this broadcast footage.` Frame
    corners + touchline bands here are dark stands/boards (V≈32–46), NOT pitch; the variance flag fires on
    every boundary region (hue_std 35–44, sat_std 68–70) and the median it would emit ([80,83,35]) is not
    grass. The clean pitch `center` control reads tight+trustworthy ([68,48,89], flag clear), so the flag
    discriminates correctly. **This is the honest failure the spec's ISSUE(med) anticipated and, per SPEC
    §2, it JUSTIFIES the eyedropper fallback** (auto-corner-sampling does not generalize to broadcast
    framing). AMENDS the §OWN-3 proposition's implicit assumption that corner-sampling would work here.
  - `FINDING (med · P1) — the adaptive mask CONCEPT works when fed a trustworthy profile.` The v3 sheet
    (`calibration_hsv_sheet_v3.png`, same 20 crops as v2), built from a trustworthy clean-region stand-in
    profile, covers turf and does NOT paint the neon-lime shirt (the v2 §OWN-1 failure). v3 background
    fraction range 0.2%–7.3% across {0.6,0.5,0.4} (vs v1≈0 / v2 0.3%) — a trustworthy mask makes background
    dominance MATERIAL (1.6% @0.5), but only when fed a good profile, which the auto-sampler does not
    deliver on this footage. **Owner acceptance of the v3 sheet PENDING.** Background-arm wiring stays
    gated on BOTH the crop-gate pod verify AND owner-accepting v3.
- `INFO (housekeeping)` — the §A3 section is duplicated VERBATIM in the report file (two full copies);
  the file also now carries §A1-recal + §OWN-*. De-dup pending (AG-suitable light fix).


---

## 29. Four pre-pod dispatches landed (2026-07-07, session 28) — wiring PASS x2, adaptive-turf concept works but auto-sampler fails on broadcast, X4 settles the two-pass question

Source: four agent reports read in full this session — cropgate_wiring_audit.md + _v2.md,
daptive_turf_build.md, X4_forward_only.md. All four are docs-only; no default flipped anywhere.

### 29.1 Crop-gate wiring audit — PASS, independently twice
- FINDING (high · P1) — the crop-gate 5-file wiring is clean. TWO independent Antigravity audits
  (a primary + a self-labelled §28.6 re-verification) both PASS all 5 files: config keys/defaults,
  torch-free crop_gate.py, Stage-2b 4-point gating with additive columns + inert OFF branch, consumer
  crop_gate=None byte-identity + floor-never-starves, Stage-6 gate threaded into BOTH build_track_appearance
  call sites (V1 veto L212 + G1 proposer L243), no import cycle. Only a low observation (below-height/oob
  sentinel rows, never read because embed_valid=False). The pod C1a/C2 is de-risked on every
  static-checkable dimension; pre-change baseline parquet is 85,101,777 bytes.
- INFO — the v2 audit incidentally confirms the adaptive-turf build already landed in crop_gate.py
  (5 REID_TURF_ADAPTIVE_* imports present) and that those imports are INERT on the shipped gate path.

### 29.2 Adaptive turf — concept validated, auto-sampler fails on broadcast framing
- FINDING (med · P1) — the adaptive-mask CONCEPT works: fed a trustworthy turf profile, the v3
  calibration sheet covers turf and does NOT paint the neon-lime shirt (the §OWN-1 failure is gone).
  The S-cap at 145 is the neon-kit guard.
- FINDING (med · P1) — the auto-boundary sampler is UNTRUSTWORTHY on this footage. Frame corners +
  touchline of a 16:9 broadcast frame are dark stands/boards (V≈32-46), NOT pitch. The variance flag
  fires on every boundary region and correctly refuses the profile. This is the anticipated failure mode;
  it JUSTIFIES the eyedropper fallback (a ~30s/game grass-click UI) for broadcast footage. The variance
  flag discriminates correctly (clean center region passes).
- CORRECTION (med) — background is MATERIAL under a trustworthy mask, not null. Re-scored on the A1
  14,740-crop population with the trustworthy (clean-region stand-in) profile: background-dominated
  fraction v3 = 0.8%-19.8% across {0.6,0.5,0.4}, 6.0% at 0.5 — vs v1/v2's ≈0%. This does NOT certify a
  production number (it used a stand-in, not the auto-sampler, which fails here), but it establishes that
  a trustworthy mask makes background material. The v2 "TRUE NULL" reading stays retired (§28.5); the
  reconciled position sharpens: background is material-when-measurable, and measurability needs the
  eyedropper on this footage.
- DECISION — adaptive path is BUILT, additive, byte-identical (C1a/C1b smoke PASS), background arm
  still default-OFF + stubbed. Owner acceptance of the v3 sheet PENDING. Background-arm wiring still gated
  on BOTH pod-verify PASS AND owner-accepting v3 AND a trustworthy-profile path (eyedropper).

### 29.3 X4 forward-only ablation — the backward pass is coverage+purity, NOT de-fragmentation
- FINDING (med · P2) — on un_test1_base, identical 6→9 code, the backward pass + merge buys +314
  unique detections (97.0%→98.9% of NMS-kept; 116 birth-warmup + 202 mid-gap), 14 backward-only orphan
  tracks, and resolves 2 forward ID-switches (0/27 NONE false-merge vs fwd-only 2/27) — at the cost of
  1,995 DUPLICATE detection-assignments, +1.3 frags/true-player (7.1 vs 5.8, two-pass WORSE), ~20 more
  IDs, 2x tracker compute.
- FINDING (med) — NEITHER pass reduces the true-player fragmentation the appearance connector targets
  (7.1 frags/player survives). Forward-only looks "competitive" on raw frag COUNT only because it covers
  314 fewer detections. Consistent with FINDINGS §15/§20.
- CORRECTION (med) — the requested score_labels.py % per-config column CANNOT be validly produced:
  the harness is substrate-fixed (measures appearance-arm model quality, event indices rebind when track
  spans change). The config-comparable owner-grounded metrics are frags/true-player + NONE false-merge,
  reported instead. Agent correctly refused the invalid number.
- PROPOSITION (low) — the 1,995 duplicate-assignment defect is the same co-present backward-orphan
  overlap as G1-copresent (§22.3); worth a follow-up but not booked as X4.
- INFO — a one-pass DECISION is NOT free (costs 2% coverage + 2 ID-switches) but removes the duplicate
  tax + halves compute; the trade depends on the replacement tracker's native re-acq (feeds C1/CameLTrack).

### 29.4 Owner build requests (this session) — recorded, sequenced behind the pod verify
Owner raised four production-accuracy asks; recorded here, specced separately (do NOT collide with the
in-flight crop-gate pod verify, which owns stage_2b_embed.py + crop_gate.py byte-identity):
- OPEN (P1) — larger/context crops for embedding — Stage 2b currently crops the CLAMPED bbox exactly
  (rame_bgr[cy1:cy2, cx1:cx2], verified L676-687) then stretch-resizes to REID_INPUT (no context
  margin, no aspect-preserve pad). Owner wants a padded/context crop so the embedder sees the whole
  player, not a tight/partial box. This is a Stage-2b producer change — an ablation (does a context
  margin improve score_labels?), NOT a blind change.
- OPEN (P1) — sample best crops instead of embedding every detection — Stage 2b embeds EVERY NMS-kept
  det (verified: per-frame loop embeds all), which owner notes is compute-wasteful. A per-track best-K
  crop sampler would cut embed time. BUT: intersects X3 HARD — X3 proved all-frame VOLUME is the signal
  (92% vs top-K 66%); a naive best-K sampler risks the exact quality collapse X3 measured. Any sampler
  must be measured against X3's floor, not assumed to help.
- OPEN (P1) — Stage-5 merge fix + GMC scale — owner suspects the Stage-5 merge and wants GMC at 2x
  instead of 4x downscale. X4 §2.5 corroborates a real Stage-5 defect (1,995 duplicate assignments from
  co-present backward-orphan overlap the 1:1 merge can't absorb). GMC scale is a separate accuracy knob.
- DECISION — these are sequenced AFTER the crop-gate pod verify returns, because two of them
  (context-crop, best-K sampler) modify the exact files under byte-identity verification. Speccing now,
  dispatching after C1a/C2 PASS, avoids invalidating the pod run in flight.

---

## 30. S1 Stage-5 duplicate audit + owner accepts adaptive-turf v3 (2026-07-07, session 28)

### 30.1 S1 result — the 1,995 duplicates are a MISSING per-detection invariant, dedup (option b) favoured
Source: 2026-07-07_session28_S1_stage5_duplicate_audit.md (Claude Code, local, reconstruction
sanity-checked against stage_5: 80 merge pairs / 31 orphans, orphan_sets_match=True). Read in full.

- FINDING (med · P1) — 1,995 confirmed; every duplicated (frame_id, src_det_idx) appears under EXACTLY
  2 track_ids (0 keys with 3+). Highly concentrated: 52 distinct track-pairs generate all of it, top-20
  pairs = 90.2%.
- CORRECTION (med) — the spec/X4 "near-all fwd×orphan" hypothesis was incomplete. TWO mechanisms:
  1,387 (69.5%) fwd×orphan (the 1:1-Hungarian orphaning X4 predicted) + **608 (30.5%) fwd×fwd** — a
  forward/backward pass ID-DISAGREEMENT carried through the merge (_merge_pair writes the backward
  box's src_det_idx without checking whether another forward track already owns it). The fwd×fwd bucket
  was not anticipated and a many-to-one merge would NOT touch it.
- FINDING (med) — the smoking gun is small. Of the 1,387 fwd×orphan, only 787 (5 pairs, 4 distinct
  orphans {200001,200014,200022,200026}) came from the 1:1 Hungarian REJECTING a genuinely mergeable
  pair. The other 600 fwd×orphan are high-IoU / LOW-temporal-overlap = the same detection on a few
  shared frames of otherwise-DISTINCT co-present segments — a full track-merge would be WRONG.
- FINDING (med) — H2 eligible_unmatched == the mergeable core, exactly. The 4 orphans behind the 787
  smoking-gun keys are IDENTICAL to H2's eligible_unmatched bucket {200001,200014,200022,200026}. The
  Stage-5 duplication is a STRICTLY LARGER population than either the H2 lever (787 keys, 39%) or the
  parked G1-copresent lever (owner co-present overlaps 13 dup-generating forward ids at the identity
  level, but the defect is per-detection double-count, not a re-acq proposal, and 30% has no orphan).
- ISSUE (med) — single root cause — Stage-5 never enforces that a physical NMS detection
  (frame_id, src_det_idx) maps to ≤1 output track. Neither _merge_pair nor the orphan step dedups by
  detection identity. Both sub-mechanisms are the same missing invariant.
- PROPOSITION (P1, favoured) — option (b): a co-present dedup pass keyed on (frame_id, src_det_idx).
  Covers ALL 1,995 (both mechanisms) with ZERO false-merge risk (same detection = same physical box;
  dropping a copy never merges distinct players). Tie-break: (1) trust the forward pass for a detection
  it owns in stage_3, (2) else higher-conf box, (3) else fwd-canonical over orphan. Rejected: (a)
  many-to-one merge covers only 787/1,995 AND mis-merges the 600 low-overlap distinct pairs; (c) defer
  to Stage-8 GSI masks not removes (stages 6-7 run on duplicates first, inflating frag). Fix is a
  SEPARATE later dispatch; measurement gate = re-run 6->9, confirm 0 duplicate keys + frags/NONE no
  regression. Owner-gated.

### 30.2 Owner ACCEPTS adaptive-turf v3
- DECISION — owner accepted the calibration_hsv_sheet_v3.png concept (overlay covers turf, excludes
  neon kit). The adaptive mask is the approved replacement for the fixed HSV mask. Background is material
  under it (6% @0.5, §29.2). Still gated for WIRING into the crop-gate background arm by: (1) a
  trustworthy per-game profile path — auto-sampler fails on broadcast, so the EYEDROPPER fallback is now
  the required next build for that arm; (2) crop-gate default-OFF stays until the accuracy pod run. The
  v3 concept-acceptance UNBLOCKS the eyedropper build (promoted from parked to buildable).

---

## 31. A4 result (fix-b RETIRED), S1-fix BUILT, crop contamination escalated, co-present brief (2026-07-09, session 28)

### 31.1 A4 same-player rate — fix (b) window-widening RETIRED as a recall lever
Source: 2026-07-09_session28_A4_RESULT_and_cropquality_FORCHAT.md (owner labelled 60/60).
- FINDING (high · P1) — the >240f near strict-after tail is **~5% same-player** (3/60 SAME, 50
  DIFFERENT, 7 UNSURE), 83% different-players. Per band: 240-400f=10%, 400-700f=0/20, 700+=5%. CI wide
  (1.7-13.7% at n=60) but the direction is robust: the tail is overwhelmingly two-distinct-players
  sequential-and-nearby, NOT one player re-acquired.
- DECISION (P1) — **fix (b) window-widening is RETIRED as a fragmentation-recall lever** (was
  UNDER-CONDITIONED behind the A4 gate, §27.3; the gate resolves AGAINST it). Widening
  AFLINK_MAX_GAP_FRAMES to admit the >240f tail buys ~5% recall at ~90% false-merge candidate cost.
  Connector lever list collapses to: (a) crop-gate · (c) retrain · G1-copresent (largest, 57.5%).
  Window widening drops off the board.

### 31.2 CROP CONTAMINATION escalated — owner-flagged, quantified, discrepancy for chat
- ISSUE (blocking for the appearance/ReID line · P1) — owner reports (and A4 quantified on 254
  sampled UNGATED crop boxes): **54.7% multi-player contamination (IoU>0.10), 39.0% heavy (IoU>0.30),
  7.5% sliver/partial-body.** Raw detection boxes feeding the embedder on the fragmentation population
  are mostly not-cleanly-one-identity. This is a PLAUSIBLE ROOT CAUSE of the standing
  jersey/same-kit-appearance-at-chance floor, and it threatens the #8 retrain (feeding it contaminated
  crops).
- ISSUE (discrepancy · P1, for chat to reconcile) — A1 measured multi-person at 2.8-9.4% of embed
  inputs; the crop-gate smoke measured 9.24%; this A4 population shows 54.7%/39.0%. The 5-6x gap is
  partly DEFINITIONAL (A4's IoU-with-another-box proxy vs A1/gate's multi_person definition) and partly
  POPULATION (the >240f near tail is SELECTED for fragmentation = exactly the crowded-contact frames
  where isolation fails). **Chat must reconcile: does the crop-gate (calibrated to ~9% average) actually
  catch the 39-55% contamination on the fragmentation population, or let most through?** This is the
  key open question for whether the built crop-gate is sufficient.
- INFO — the "stretched" complaint is NOT visible at box level (aspects normal, median h/w 2.33); it
  most likely comes from the stage-2b model-input resize (fixed embed input, non-aspect-preserving) —
  UNMEASURED, ties to spec C1 (context-crop / aspect-preserve ablation). Confirm against 2b preprocessing.
- PROPOSITION — options forwarded (not decided): verify+enable the built G1-cropgate but FIRST confirm
  it catches fragmentation-population contamination; treat clean single-identity crops as a hard
  precondition to crediting appearance/retrain work; re-audit isolation with a real single-vs-multi
  classifier (not the box-IoU proxy) + confirm/deny the model-input stretch.
- CORRECTION + RESOLVED (T2 reconcile, 2026-07-09, Claude Code) — the discrepancy is RECONCILED and the
  54.7%/39.0% is CORRECTED down. T2 reproduced A4's numbers exactly (tracked-`original` reference:
  53.5%/38.6%) and decomposed them: **73 of the 98 heavy (IoU>0.30) flags = a crop overlapping its OWN
  `src_det_idx`** — the "second body" is the crop's own DUPLICATE track (the S1 1,995 duplicate
  assignments), NOT another player. Real multi-person heavy on the frag pop is **~10%** (NMS-dedup
  reference 12.6%, matching the 25 genuine-second-body flags). So A4's 39% is ~74% S1-duplicate artifact
  (fixed by the built `STAGE5_DEDUP`, default-OFF) + a loose IoU>0.10 threshold — NOT a crop-gate gap.
  **The built gate is SUFFICIENT for real multi-person: it flags 30.7% of the frag pop and catches 100%
  of the NMS-heavy crops (containment arm covers what IoU misses).** The 5-6x gap = mostly reference-set
  duplicate artifact + definition; the genuine crowded-tail population lift is ~3.3x (9.4%→31% gate-def),
  modest. Do NOT lower gate thresholds (sweep shows general-pop over-flag cost = the X3 floor). STILL OPEN
  and orthogonal to this gate: slivers (7.5%) + the 2b model-input stretch. Report:
  `docs/data/changes/2026-07-09_session28_T2_cropgate_reconcile.md`; script `scripts/probe_bpbreid/t2_cropgate_reconcile.py`.

### 31.3 S1-fix BUILT — better than neutral
Source: 2026-07-07_session28_S1FIX_stage5_dedup_build.md.
- FINDING (med · P1) — Stage-5 per-detection dedup built default-OFF, STAGE5_DEDUP_ENABLED.
  C1 byte-identical (SHA cb852fe0). C2: 1,995 -> 0 dups, ALL resolved by rule-1 (forward-owner). C3
  BETTER than neutral: frags/player 7.1 -> 6.2 mean (3.5 -> 2.0 median), NONE false-merge 0/27 -> 0/27
  (zero new), coverage 1500 unchanged, 5 phantom orphans correctly vanish (100%-contained, zero unique
  coverage). AG to verify C1 SHA + independent 5->9 C3. Flips ON only in the assembled accuracy pod run.

### 31.4 Co-present decision brief assembled (owner to decide)
Source: 2026-07-07_session28_copresent_decision_brief.md. Evidence: 57.5% size (§26.2), all 5 HARM
co-present (§25), Stage-5 dup overlap (§30.1: 5 fwd_ids match owner co-present physical ids
{73,100,122,138,143} in the fwd×orphan CSV; the §30.1 headline 13 is the full-population figure incl.
fwd×fwd — consistent, not contradictory), H2 eligible_unmatched == S1 787-key core. Options framed EVEN:
A keep-parked (S1 dedup + retrain only) · B promote to active P1 now · C sequence right after S1 fix. No
recommendation; owner decides. State-notes: S1 dedup (b) already BUILT default-OFF; fix (b) retired by
A4 — leaving **G1-copresent the largest remaining uncommitted connector lever.**

### 31.5 T1 ID-switch audit — tracker core is NOT the failure; swap NOT justified on this axis
Source: 2026-07-09_session28_T1_idswitch_audit.md (Claude Code, local, measurement-only). Answers the
owner's session-28 tracker challenge with numbers; GATES any tracker-swap dispatch (X5/C1/H5).
- `FINDING (high · P1)` — **ID-switches are RARE on run_test1_base.** (1) Kinematic, magnitude-gated to
  player-scale teleports (the only signature a real switch leaves): shipped stage_9 = **0** jumps ≥0.5h
  across 0/87 tracks; raw stage_5 = 5 (≥0.5h) / 4 (≥1.0h) concentrated in ONE track (t2). 99% of
  ">5×median" steps are sub-0.3h fast-run/jitter — an unfiltered count massively over-states switches;
  Stage-8 smoothing removes even the few. (2) Crossing: 128 IoU>0.3 episodes, 28 embedding-analysable,
  **0 suspected swaps** on both occduke8 (self~0.91 vs cross~0.66) and prtreid — the null has real power,
  identities are preserved across crossings, not exchanged.
- `FINDING (high · P1)` — **neg-graph ID-switch blindspot ARCHITECTURALLY CONFIRMED** (974 edges): an
  intra-track switch generates no merge proposal, so the neg-graph is never consulted and structurally
  cannot veto it. The owner's point is validated — but it is real-yet-low-volume here.
- `DECISION (P1)` — **fix-in-place, do NOT swap the tracker on the ID-switch axis.** Effort belongs on
  conf-scaled Kalman measurement noise (trust occluded detections less), the crop-gate, and co-present
  handling — not a swap. **X5/C1 (CameLTrack) and H5 now carry a GATE note:** the reason to prefer a
  learned/occlusion-robust tracker would have to be FRAGMENTATION, not tracker-core ID-switching, which
  T1 shows is not the dominant failure.
- `INFO (proxy limit, honest)` — no full ground-truth; crossing swaps rely on an embedder measured-weak
  on this casual footage → swap counts are a FLOOR, not a ceiling. Signals reported separately, never
  summed into one "switch rate".

### 31.6 Net after T1+T2 — the crop-contamination blocker is downgraded, the tracker question is closed
- `INFO` — with T1 (tracker core fine) and T2 (gate sufficient; 74% of A4's "39% contamination" was the
  S1 duplicate-assignment artifact, real heavy multi-person ~10%, gate catches 100% of it) both closed,
  the §31.2 "live blocker" is RESOLVED: the appearance floor is not gated on a crop-gate recalibration or
  a tracker swap. The remaining crop-quality levers are narrower and orthogonal to the gate: **partial-body
  slivers (~7.5%, A4) + the 2b model-input stretch (unmeasured, ties to spec C1)** — plus flipping the
  built `STAGE5_DEDUP` in the accuracy pod run, which removes the duplicate-driven bulk for free. Ship
  gates unchanged: #8 retrain + LG1.

## 32. swin6 (#8) accepted + wired as the appearance producer/consumer (Session 29, 2026-07-10)

Context: two epoch-120 cross-split Swin-B checkpoints (K=6, D=512, vis-head ON, `learnable_attention`)
probed (Part A), ported into Stage-2b (compat smoke 420/420 keys, 0 mismatch), ship-gate-eval'd (Part C),
and wired default-OFF as the production appearance path (this session).

- `DECISION (owner · P0)` — **swin6 accepted as the in-domain appearance model.** Part C: ROC-AUC
  **0.9645** (> occ-duke 0.937 — better stranger rejection, NEG-top median cosine 0.836→0.645);
  vis-weighted **91.7%** candidate-ID on the 73-event owner set. The un-passable "beat arm-E >92%"
  accuracy bar is DROPPED (arm-E itself never cleared it; the comparison was against a non-shippable
  CC-BY-NC baseline). #8 now iterates against an absolute AUC/floor trend, not a license-blocked interim.
- `FINDING (high)` — **the in-domain visibility head WORKS; vis-weighted beats vis-free** (91.7% vs 86.3%,
  Part C.2). The occ-duke "vis-free wins" result was OUT-OF-DOMAIN and does NOT transfer. `CORRECTION`
  — retires the standing assumption (FINDINGS § Phase-B era) that the BPBReID visibility head is
  domain-broken at 58px crops: TRUE for the pedestrian occ-duke checkpoint, FALSE for the in-domain
  swin6 head. The wired cross-tracklet metric is therefore `masked_mean_cosine` (`M_`, jointly-visible
  parts, thresh 0.5), NOT the vis-free `mean_cosine` (`E_`). NaN→abstain when no part is jointly visible.
- `FINDING` — **floor re-derived on swin6, owner-label-keyed, leakage-clean** (test1←from_test2, wired
  metric): **`REID_APP_SIM_FLOOR = 0.9098`** (Youden-J), ROC-AUC 0.9645 (matches Part C.2 exactly).
  **0.9186 (occ-duke) RETIRED.** `score_labels` arm-G = 66/72 = 91.7% via the wired metric; arm-E
  unchanged 92% (occduke, non-shippable). `SR2` honoured — computed, not carried.
- `CORRECTION (three spec contradictions owner-resolved, so they don't re-bite):` (1) SR4 was
  self-contradictory (asked for 91.7% but pinned `mean_cosine`, which yields 86.3%) → wired metric is
  `masked_mean_cosine`; `mean_cosine`/`aggregate_track_parts` untouched (SR3 intact). (2) No unified
  `bpbreid_swin6` backend key exists (only the two cross-split checkpoints); consumer reads what
  Stage-2b PRODUCED → repoint `REID_APP_EMBED_BACKEND` only, `REID_BACKEND` default stays `prtreid`.
  (3) A second hardcoded part-count (`build_label_tool.py:70 cohortF` `np.ones(8)/8`, twin of the
  already-fixed `score_labels.py`) parametrized to `np.ones(K)/K`.
- `CORRECTION (blocking-gate, retires my STEP-1 framing)` — **the pod full-run `main`-vs-branch C1 SHA
  is NOT needed and its drafted command was DEFECTIVE.** Three reasons: (a) `REID_EMBED_ENABLED=0`
  SKIPS Stage 2b → `stage_2b_embeddings.parquet` is never produced on the OFF path, so the only OFF
  artifact is `stage_9_final.parquet`; (b) baseline cannot be `main` — the branch carries ~1790 lines of
  unrelated prior work, so it would diff for reasons unrelated to the wiring; (c) the OFF path is
  all-CPU and AFLink-OFF is already proven byte-identical (stage_6 hash `01efe500…d825527`), stages 7–9
  untouched ⇒ `stage_9_final` identical BY CONSTRUCTION. **C1 is CLOSED locally.** The STEP-1 pod SHA is
  DEMOTED to OPTIONAL; the corrected optional recipe (git-stash 3 files, `--stages 6,7,8,9` on frozen
  stage_5, target `stage_9_final` only) is in `2026-07-10_session29_NEXT_pod_c1_and_sequence.md`.
- `DECISION` — **the true next pod dispatch is the crop-gate pod verify, baseline taken directly on
  swin6's OFF path** (no separate C1 pod run precedes it). Then C1 crop-quality ablation → C2 sampler →
  assembled accuracy run, all measured against swin6. G2 (Stage-5b sampled producer, built + acceptance
  PASS this session: K=10+gate-ON 93.1% vs full-2b 91.7%, 21.6× fewer embeds) dispatchable in parallel,
  scored against the 0.9098 floor.
- `INFO (LG1)` — swin6 is model-side license-clean (Swin-B≠HRNet, timm-MIT init, no occ-duke weights).
  LG1 is now a "production-ready DISCRIMINATION" gate (is swin6 good enough to ship ON?), not a
  CC-BY-NC checkpoint gate. Default-OFF stays compliant; flip-ON stays owner-gated.
- `RESOLVED (was OPEN) — ship-gate re-base FORMALIZED (2026-07-10, SPEC + scorer).` The "absolute
  AUC/floor trend + co-present HARM recovery" acceptance is now a written criterion with three NAMED
  thresholds — **G-A** `derive_app_floor` ROC-AUC ≥ **0.95** (primary stranger-rejection floor),
  **G-B** `score_labels` candidate-ID ≥ **90%** (a FLOOR, not a beat-target), **G-C** co-present
  separation AUC ≥ **0.97** with no HARM-recovery regression (ratchet: +≥2 HARM raises the bar). Ships
  iff G-A AND G-B AND G-C. Scorer `scripts/probe_bpbreid/ship_gate_verdict.py` (measurement-only,
  thresholds as named constants citing the SPEC) reproduces SPEC §4: **swin6 → SHIPS-ELIGIBLE**
  (0.9645 / 91.7% / 0.99, HARM 1/6); **occ-duke arm-E → NOT ship-eligible** (G-A 0.937<0.95 — retired
  on the merits, not just LG1). SPEC `2026-07-10_session29_SPEC_shipgate_rebase.md`; study
  `2026-07-10_session29_shipgate_rebase.md`. **Still 👤 owner-gated:** owner ratifies the three
  thresholds (the one sign-off); Antigravity verifies the reproduction. The old un-passable ">92%
  beat arm-E AND AUC>0.937 conjunctive" bar is RETIRED by name.
  (2) **5 same-kit co-present HARM** (Part C.3) — aggregate co-present AUC ~0.99 but 5 appearance-
  ambiguous co-present pairs persist; an #8-DATA-iteration target (more/robust labelled co-present
  data), not a wiring or merge-logic problem. `CORRECTION` — "same-kit" here means visually-ambiguous
  co-present individuals in CASUAL clothing, NOT literal matching kits (the same-kit domain framing was
  retired 2026-07-09); the label persists in Part C prose and should read "appearance-ambiguous".

- `RATIFIED (owner · P0, 2026-07-11 session 30)` — the three ship-gate thresholds are ACCEPTED as-is
  (G-A AUC ≥ 0.95 · G-B acc ≥ 90% · G-C co-present AUC ≥ 0.97). G-B confirmed = wired-metric harness value
  (arm-G via `masked_mean_cosine`, 91.7%), NOT a separate `score_labels.py` call. Ship-gate STATUS:
  **LOCKED** (AG verify PASS 2026-07-11T16:11Z; report `docs/data/changes/2026-07-11_session30_shipgate_AG_verify_REPORT.md`) — all three gates PASS, threshold constants un-drifted (0.95/0.90/0.97), G-B = wired harness (arm-G), all six numbers reproduce exactly. swin6 stays SHIPS-ELIGIBLE,
  occ-duke arm-E NOT; the ">92%-beat-arm-E" bar stays retired. No default flipped ON.

# Implementation Plan — BoostTrack++ Fragmentation Fixes (Revised v2)

> [!IMPORTANT]
> This is a correction of an earlier draft. It keeps the good parts (no
> tracker swap, surgical diffs, staged verification) and removes/gates the
> parts that weren't backed by evidence yet. The "What Changed" table below
> tells a cold-start agent exactly why each item differs from any earlier
> version it might have seen.

## What changed vs. the original draft, and why

| Item | Original draft | This version | Why |
|---|---|---|---|
| Fix 1 (cascade priority) | Implement directly | Implement, but **verify `min_hits`/`confirm_hits` value first** | If that value is `1` (previously flagged as a root cause elsewhere in this project), the fix as written makes every track — including noise — permanently "confirmed," which is worse than the bug it fixes |
| Fix 2 (two-threshold detection) | Implement, re-run Stage 1 on GPU | **Gated behind a diagnostic script run.** Do not re-run Stage 1 until the diagnostic confirms detection-threshold filtering (not buffer/velocity issues) is the dominant cause | The GPU re-run is expensive and only fixes one of three competing hypotheses for the fragmentation cliff; running it blind risks paying the cost for no benefit |
| Fix 3 (AFLink velocity score) | Add as 4th term in unweighted average | Add as a **hard reject gate** (implied speed) plus a **secondary tie-breaker**, not a diluted vote | An averaged vote can still pass if other terms compensate — exactly how the existing 16 confirmed impossible-speed stitches passed scoring in the first place |
| Fix 4 (ghost filter) | Implement (static pixel box) | Implement as-is, but **explicitly labeled as an interim fix** | Correct for this clip's zoom level; wrong at other zoom levels since Pixellot's crop is dynamic. Ship it now for the quick win, track it as tech debt |
| Rearch 1 (remove backward pass + merge, force single chunk) | Implement | **Dropped.** Replaced with: extend chunk overlap window / reduce chunk count | Production target is a 52-minute clip (~78k frames) where chunking exists specifically to avoid OOM. Rearch 1 only "works" at test-clip scale; at production scale you re-enable chunking and the orphans/boundary-breaks come right back. It also deletes the backward pass's recovery value (catching what the forward pass missed) without ever measuring what's lost. |
| Rearch 2 (backfill cleanup) | Implement | Implement, unchanged | Pure dead-code removal, no behavioral risk |
| Rearch 3 (GMC downscale 4.0→2.0) | Implement directly | **Gated behind a measurement step** (log ORB inlier count / homography residual at current setting first) | This was an open hypothesis, not a confirmed finding. Paying ~85ms/frame more (compounding badly across a future 52-min clip) on an unmeasured guess is a bad trade |
| Rearch 4 (renumbering) | Implement last | Implement last, unchanged | Cosmetic, no risk, fine as-is |

---

## Phase 0 — Required diagnostics (run before any matching-logic changes)

> [!WARNING]
> Do not proceed to Fix 1, Fix 2, or Rearch 3 until the relevant diagnostic
> below has been run and its result recorded. This phase is cheap (no GPU
> re-runs, no architecture changes) and prevents the most expensive mistake
> in the original draft: committing to fixes for hypotheses that haven't
> been confirmed.

### D1 — Confirm `min_hits` / `confirm_hits` value
Find wherever `min_hits` is set (config or tracker constructor default) and
record its current value.
- **If `min_hits == 1`:** Fix 1 as designed will make `is_previously_confirmed()`
  true after a single hit, permanently. Flag this — Fix 1 needs an adjusted
  `min_hits` value (e.g. 3-5) alongside the `hits`-vs-`hit_streak` change, not
  just the pool-assignment logic change alone.
- **If `min_hits` is already >1:** proceed with Fix 1 as designed.

### D2 — Run the break-classification diagnostic
Run `debug_track_breaks.py` (already in the repo / outputs from the prior
debugging session) against `stage_1_detections.parquet` and
`stage_3_tracks_forward.parquet`. Record the verdict distribution.

- **If `H3_FILTERED_BY_DET_THRESH` dominates:** proceed with Fix 2 as designed
  (two-threshold detection, Stage 1 re-run justified).
- **If `H1_LOW_IOU_DESPITE_VALID_DETECTION` dominates:** Fix 2 will not help —
  the candidate detections already exist and pass threshold, they're just
  too far from the prediction. Redirect effort to the Soft-BIoU buffer
  scaling instead (see Fix 2-Alt below).
- **If `H3_NO_CANDIDATE_EVER` dominates:** this is a genuine multi-second
  occlusion problem, not a per-frame matching problem. Neither Fix 2 nor
  buffer tuning will help much; this is squarely AFLink/backfill territory.

### D3 — Log ORB-GMC inlier count / homography fit residual
Add one log line per frame at the *current* `ORB_GMC_DOWNSCALE` setting,
recording inlier match count and/or homography fit residual. Run on the
test clip, then look at the distribution.
- **If inlier counts are consistently healthy** (e.g., comfortably above
  whatever your GMC implementation treats as a minimum-viable match set):
  skip Rearch 3 entirely — the downscale isn't the bottleneck.
- **If inlier counts are frequently low/marginal:** proceed with Rearch 3
  (downscale 4.0→2.0), now backed by evidence rather than a guess.

---

## Phase 1 — Targeted Fixes (No Tracker Swap)

> [!IMPORTANT]
> **We are NOT switching trackers.** We are NOT removing the backward pass.
> We are grafting specific proven techniques onto the existing pipeline.

### Fix 1 — Cascade priority (use cumulative `hits`, not `hit_streak`)

*Prerequisite: D1 complete, `min_hits` value recorded and adjusted if needed.*

**Bug:** `is_confirmed()` checks `self.hit_streak >= min_hits`. `hit_streak`
resets to 0 on any missed frame (in `mark_missed()`), so a long-lived track
drops out of the confirmed cascade pool after a single dropped frame and
loses its detection to a newly-spawned tentative track.

**Fix — in `boosttrack.py`:**

1. Add a method that uses cumulative hits, not streak:
```python
def is_previously_confirmed(self, min_hits: int) -> bool:
    """True if track has ever accumulated >= min_hits total hits.
    Does NOT reset on a miss, unlike is_confirmed(). Prevents the
    priority-inversion bug where a veteran track loses cascade priority
    to a brand-new tentative track after one missed frame."""
    return self.hits >= min_hits
```

2. Use it for **cascade pool assignment only** in `update()`:
```python
confirmed_idx = [
    i for i, t in enumerate(self._tracks)
    if t.is_previously_confirmed(self.min_hits) and not t.is_dead(self.max_age)
]
tentative_idx = [
    i for i, t in enumerate(self._tracks)
    if not t.is_previously_confirmed(self.min_hits) and not t.is_dead(self.max_age)
]
```

**Do NOT change** the *output* filter — that should keep using
`is_confirmed()` (streak-based) so tracks that haven't been seen recently
don't get emitted.

**Verification:** after D1's `min_hits` check, confirm the tentative pool
still meaningfully filters out short-lived noise tracks on a test run —
i.e., that this fix doesn't quietly disable the tentative/confirmed
distinction altogether.

---

### Fix 4 — Stage 9 ghost filter (interim fix — ship now, replace later)

**Current state:** Gate 4 in `stage_9_emit.py` uses a static
`[0,1920]x[0,1080]` box and only warns; it never filters.

**Fix:** Make it an actual hard filter. Drop tracks where:
- total track length < 15 frames, AND
- track centroid (median x-position) falls in the outer 5% of horizontal
  frame space (x < 96px OR x > 1824px)

> [!NOTE]
> **This is explicitly an interim fix, not the durable one.** It's
> calibrated for this clip's current zoom level. Pixellot's crop is dynamic
> (confirmed: no per-frame homography correction exists anywhere in this
> codebase), so a fixed pixel threshold will be wrong at other zoom states —
> too permissive on wide shots, too aggressive on tight zooms. Track this as
> a follow-up: derive a per-frame pitch mask by reusing the same ORB-based
> affine warp already computed for GMC, anchored to one manually-calibrated
> reference frame.

Agent instructions: read the full `stage_9_emit.py` file first and confirm
exact frame dimensions / current Gate 4 logic before editing — don't assume
the numbers above match the literal code without checking.

---

### Fix 3 — AFLink: hard speed gate + velocity-direction tie-breaker

**Problem with the original design:** adding velocity-direction cosine as a
4th term in an unweighted average with spatial/temporal/size proximity means
a stitch with an obviously impossible implied speed can still pass if the
other three terms look fine — which is consistent with how the existing 16
confirmed-impossible-speed stitches got through in the first place. An
averaged vote dilutes a hard constraint instead of enforcing it.

**Fix — in `aflink.py`:**

1. **Add a hard rejection gate, computed first, before any scoring:**
```python
# Hard gate: reject any candidate stitch whose implied speed is physically
# impossible, before it ever reaches the soft scoring stage.
MAX_PLAUSIBLE_PX_PER_FRAME = 20.0  # calibrated from confirmed-impossible audit

gap_frames = b.start_frame - a.end_frame
if gap_frames > 0:
    centroid_dist = np.hypot(b.head_cx - a.tail_cx, b.head_cy - a.tail_cy)
    implied_speed = centroid_dist / gap_frames
    if implied_speed > MAX_PLAUSIBLE_PX_PER_FRAME:
        continue  # hard reject -- do not score this pair at all
```

2. **Then** extend `TrackletSummary` with velocity fields (tail velocity at
   end of tracklet A, head velocity at start of tracklet B), computed via
   linear fit on the last/first 5 frames — same approach as
   `debug_track_breaks.py`'s `constant_velocity_predict()`.

3. **Use velocity-direction cosine as a tie-breaker among candidates that
   already passed the hard gate and the existing score threshold** — not as
   an averaged-in vote:
```python
# Among candidates that already clear the existing score threshold,
# prefer the one whose velocity direction is most consistent.
speed_a = np.hypot(a.tail_vx, a.tail_vy)
speed_b = np.hypot(b.head_vx, b.head_vy)
if speed_a > 0.5 and speed_b > 0.5:
    cos_sim = (a.tail_vx * b.head_vx + a.tail_vy * b.head_vy) / (speed_a * speed_b)
else:
    cos_sim = None  # neutral -- don't penalize stationary endpoints

# Keep the existing 3-term score as the primary gate. Use cos_sim only to
# break ties between multiple candidates that pass it, preferring higher
# cos_sim. Do NOT average cos_sim into the primary score.
```

**Verification:** re-run the same physically-impossible-speed audit used
before (>20px/frame implied speed across the stitch gap). Target: 0 such
stitches post-fix, not just "fewer."

---

### Fix 2 — Two-threshold detection matching (GATED — only proceed if D2 says H3 dominates)

> [!WARNING]
> **Do not implement this until Phase 0 / D2 is complete and shows
> `H3_FILTERED_BY_DET_THRESH` as the dominant verdict.** If D2 shows H1 or
> H3_NO_CANDIDATE_EVER dominant instead, skip to Fix 2-Alt or Fix 2-Skip
> below. This avoids an expensive GPU re-run that may not move the needle.

If gated open, implement as originally designed: lower YOLO inference
threshold to save sub-threshold detections, tag a `conf_tier` column
(`high`/`low`) in Stage 2, and add a third matching stage in `boosttrack.py`
where low-confidence detections can only re-associate with already-*lost*
tracks (`time_since_update > 0`), never spawn new ones.

Files touched: `config.py`, `stage_2_nms.py`, `stage_3_track_forward.py`,
`stage_4_track_backward.py`, `boosttrack.py`. No changes needed in
`matching.py` (existing `hungarian_match()` works unchanged on the low-conf
pool).

#### Fix 2-Alt (if D2 shows H1 dominant instead)
Locate the Soft-BIoU inflation buffer calculation in `boosttrack.py` /
wherever the buffered-IoU expansion factor is computed. Check whether it
scales with `time_since_update` (age of the missed track) or is a fixed
constant. If fixed, change it to scale with age — e.g., inflate
proportionally to frames-since-last-update up to a capped maximum, rather
than applying the same fixed buffer regardless of how stale the prediction
is. This is a smaller, cheaper change than Fix 2 and directly targets drift
accumulation instead of detection-pool composition.

#### Fix 2-Skip (if D2 shows H3_NO_CANDIDATE_EVER dominant)
Don't spend effort on per-frame matching tuning. The fragmentation in this
bucket is from genuine multi-second occlusions exceeding what any per-frame
detector/matcher can recover. Effort is better spent on AFLink window
size/cost tuning (Fix 3 already covers some of this) or accepting these as
true breaks that need stitching downstream, not preventing upstream.

---

## Phase 2 — Architecture Changes (Revised)

### Rearch 1 — REPLACED: tune chunk overlap/count instead of removing backward pass

Original draft removed the backward pass and forced single-chunk tracking.
Dropped for the reasons in the "What Changed" table. Instead:

**Option A — Extend overlap window.** Increase the chunk overlap from 120
frames to a value comfortably longer than your worst observed occlusion
event duration (check the longest gap in the backfill histogram /
boundary-break analysis from the prior debugging session for a concrete
number). Costs a small amount of redundant compute at each boundary; no
architectural risk.

**Option B — Reduce chunk count.** Halve `TRACKER_N_CHUNKS` (e.g. 8→4).
Fewer boundaries means fewer opportunities for boundary-fragmentation, at
the cost of larger per-chunk memory/compute. Test whether this stays within
your existing OOM constraints on the full 52-minute target before adopting.

**Do both as separate, independently measurable experiments** — don't
change both at once, or you won't know which one moved the fragmentation
number.

> [!NOTE]
> Production scale (the full ~52-minute video) is the reason chunking
> exists at all. Any fix here needs to be evaluated with that target in
> mind, not just the 5-minute test clip — a fix that only works because the
> test clip is short enough to need just 1 chunk doesn't generalize.

### Rearch 2 — Simplify Stage 7 backfill (unchanged from original draft)

Remove `run_redetect_backfill()` and `run_optflow_backfill()` calls from
`stage_7_backfill.py` (already disabled, this is just cleanup). Keep
`run_interpolation()` and `run_kalman_backfill()`. Don't delete the
underlying `backfill_redetect.py` / `backfill_optflow.py` files — comment
out the calls and the related config imports/CLI args only.

### Rearch 3 — GMC downscale (GATED — only proceed if D3 shows low inlier counts)

If D3's measurement shows GMC is actually struggling at the current
downscale, proceed with the original plan: `ORB_GMC_DOWNSCALE` 4.0→2.0,
`n_orb_features` 300→500 in `gmc.py`. If D3 shows healthy inlier counts
already, skip this — there's no evidence it would help, and the latency
cost compounds badly across a future full-length run.

### Rearch 4 — Renumber stage filenames (unchanged from original draft, do last)

Cosmetic renumbering after Stages 4/5 are NOT removed (since Rearch 1 was
replaced) — this section may end up unnecessary if chunk-tuning alone
(Option A/B above) resolves enough fragmentation without touching the
9-stage structure. Re-evaluate whether renumbering is still worth doing
once Phase 1 + Rearch 1-replacement results are in.

---

## Verification Plan

| Metric | Baseline (current) | How to check |
|---|---|---|
| Unique tracks (Stage 9 output) | ~356 (5-min clip) / ~57 (per earlier message context — reconcile which baseline you're tracking against) | `df['track_id'].nunique()` |
| Ghost tracks (sub-15-frame, edge-clustered) | ~32 confirmed | Count tracks <15 frames with median x in outer 5% |
| AFLink speed-implausible stitches | 16 confirmed (3.8% floor) | Re-run the implied-speed audit script post-Fix-3 |
| `min_hits` value | unknown — **record in D1** | Direct config/code read |
| Break verdict distribution (H1/H2/H3) | unknown — **record in D2** | `debug_track_breaks.py` output |
| GMC inlier count / residual at current downscale | unknown — **record in D3** | New log line, distribution over test clip |
| Boundary vs. mid-chunk break ratio | 31.2% / 68.8% (confirmed) | Re-run after Option A/B chunk changes, compare |

Don't treat "track count went down" alone as success anywhere in this plan —
for AFLink-related changes specifically, spot-check that count reductions
are genuine same-player stitches and not new wrong-merges introduced by the
tie-breaker logic.

---

## Execution Order

1. **Phase 0 (D1, D2, D3)** — all diagnostics, no code behavior changes except logging. Cheap, required.
2. **Fix 4** — ghost filter. Cheap, safe, cleans the measurement baseline for everything after it.
3. **Fix 1** — cascade priority, with D1's `min_hits` finding applied.
4. **Fix 3** — AFLink hard gate + tie-breaker.
5. Re-run pipeline, remeasure. Decide based on D2/D3 results whether Fix 2, Fix 2-Alt, or Rearch 3 are warranted at all.
6. **Rearch 1-replacement (Option A or B)** — chunk tuning, tested independently.
7. **Rearch 2** — dead code cleanup, whenever convenient.
8. **Rearch 4** — renumbering, only if still relevant after step 5/6, do last.

---

## Prompts for New Chat Sessions

### Phase 0 — Diagnostics
```
Read @implementation_plan.md (Phase 0) and @docs/football-vision-debug.md.
Run D1 (find and report the current min_hits/confirm_hits value), D2 (run
debug_track_breaks.py against stage_1_detections.parquet and
stage_3_tracks_forward.parquet, report the verdict distribution), and D3
(add per-frame ORB inlier-count/residual logging at the current
ORB_GMC_DOWNSCALE setting and report the distribution over the test clip).
Do not modify any matching/tracking logic yet -- this is diagnostics only.
Report all three results before proceeding to anything else.
```

### Fix 4 — Ghost Filter
```
Read @implementation_plan.md (Fix 4) and @docs/football-vision-debug.md.
Read the full stage_9_emit.py file first. Change Gate 4 from a warn-only
static check to an actual hard filter per the criteria in the plan. Confirm
frame dimensions in the actual code match the plan's assumptions before
editing.
```

### Fix 1 — Cascade Priority
```
Read @implementation_plan.md (Fix 1) and the D1 result already recorded.
If min_hits == 1, flag this and propose an adjusted value before
implementing -- do not implement Fix 1's pool-assignment change against an
unadjusted min_hits=1 without confirming it makes sense. Otherwise
implement is_previously_confirmed() and the cascade pool assignment change
in boosttrack.py exactly as specified. Do not change the output filter.
```

### Fix 3 — AFLink Hard Gate + Tie-Breaker
```
Read @implementation_plan.md (Fix 3) and @docs/football-vision-debug.md.
Implement the hard speed-implausibility rejection gate FIRST in aflink.py,
computed before any scoring. Then add velocity-direction cosine as a
tie-breaker among candidates that already pass the existing score
threshold -- do NOT average it into the primary score. Re-run the
implied-speed audit afterward and report the new count of >20px/frame
stitches (target: 0).
```

### Rearch 1-Replacement — Chunk Tuning
```
Read @implementation_plan.md (Rearch 1) and @docs/football-vision-debug.md.
Implement Option A (extend chunk overlap window) and Option B (reduce
TRACKER_N_CHUNKS) as SEPARATE experiments -- do not change both at once.
For each, re-run the boundary-vs-mid-chunk break classification from the
prior debugging session and report the new percentages. Also report
estimated memory/runtime impact if this configuration were applied to a
52-minute / ~78,000-frame clip, not just the 5-minute test clip.
```

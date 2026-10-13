§8 — src_det_idx propagation (embed→track exact join)   [SPEC — Phase 1 cleared 2026-06-25; mechanical, no fallback]

READ FIRST
  - 2026-06-25_session19_s8_phase1.md (the change table is the implementation map)
  - tracker/boosttrack.py (Detection, Track.__init__/update/get_state, output filter)
  - stage_3_track_forward.py / stage_4_track_backward.py (Detection construction + emit column lists)
  - stage_5_merge_tracks.py (merge dict + orphan mint), stage_6→9 (carry-through)
  - utils.py STAGE_SCHEMAS, stage_2b_embeddings.parquet schema, PIPELINE_STATE §C

CREATE/MODIFY (additive only — must not alter tracking behavior or existing columns)
  1. boosttrack.py:53-56  — add `det_idx: int = -1` to Detection NamedTuple (default -1 covers any
     construction site that doesn't pass it).
  2. boosttrack.py — set `self.last_det_idx` in BOTH Track.__init__ and Track.update (from detection.det_idx).
  3. boosttrack.py get_state() — emit `"src_det_idx": self.last_det_idx`.
  4. stage_3 / stage_4 — pass `det_idx=int(row.det_idx)` at Detection construction; add "src_det_idx"
     to the explicit emit column lists (stage_3:~222, stage_4:~246).
  5. stage_5 merge dict (~186-195) — add `"src_det_idx": int(chosen.src_det_idx)` (follows the WINNING box;
     losing pass's index discarded — correct). Orphan mint (~327-338) inherits via grp.copy() — verify it lands.
  6. stage_6 / stage_7 / stage_8 / stage_9 — carry the column unchanged. Stage-7 synthetic rows (interp/kalman/
     redetect/optflow) = -1. Stage-8 pass through byte-identical (identity field, like is_synthetic). Verify each
     stage's column handling (some project explicitly, some pass through) and update where it would drop.
  7. utils.py STAGE_SCHEMAS — add "src_det_idx" to stage_3 … stage_9.

CONFIG KEYS: none (additive schema change, no new knobs).

BEHAVIOR
  - On each confirmed match, the matched detection's original det_idx is recorded on that frame's track row.
  - Synthetic/backfilled/no-detection rows = -1.
  - Join becomes exact: stage_9 (frame_id, src_det_idx)  ⋈  stage_2b (frame_id, det_idx), left, MANY-TO-ONE.
  - LOUD-FAIL: any box_source=="original" row that ends Stage 9 with src_det_idx == -1 is an anomaly
    (a matched row that lost its index) — log loudly with frame_id/track_id; do not silently pass.

OUTPUT SCHEMA: stage_3 … stage_9 parquet gain `src_det_idx` i64 (-1 sentinel). No other column perturbed.

ACCEPTANCE (Antigravity formal; Claude Code smoke-checks)
  - ≥99% (expect ~100%) of box_source=="original" rows in stage_9_final.parquet carry an src_det_idx that
    exact-matches a stage_2b (frame_id, det_idx) KEY (key existence, independent of embed_valid).
  - Synthetic rows = -1.
  - Re-running the Phase-B join BY KEY recovers ≥99% of original-row embeddings (vs 82.8% IoU) and lifts B2
    event coverage well above 2/31.
  - 200001+ orphan rows with a real detection now carry a valid src_det_idx (previously unjoinable).
  - Tracking output otherwise byte-identical to a pre-§8 run on the same inputs (additive column only).

CONSTRAINTS: additive (don't perturb existing columns/indices) · loud-fail on missing-index anomaly ·
  config-driven (n/a) · no behavior change to the tracker.

OUT OF SCOPE: re-embedding Stage-5 boxes (fallback — not needed); the actual embedding consumer (§3/§4).
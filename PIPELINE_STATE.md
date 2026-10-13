# PIPELINE_STATE.md — Live State Snapshot

> Branch `reid` · 2026-06-24T07:30Z (GPU-validated run on RunPod A100-class pod, 51 GB VRAM)
> Previous snapshot: commit `c399e4b` · 2026-06-22T07:29Z (CPU-only, no GPU stage).
> Stage 2b added and GPU-validated this session. Stages 1–9 unchanged from prior snapshot.

Scope: the **9+1 stage offline tracker** in `src/exp_det_track/` (entrypoint `python -m src.exp_det_track.run`). Stage 2b is an optional, gated embedding producer between Stage 2 and Stage 3. The legacy `jobs.py → track.py` (ByteTrack) path is out of scope here.

**Config-load path note:** `src/config.py` reads `os.getenv(...)` with hardcoded defaults. No `load_dotenv` exists in `config.py` or anywhere under `src/exp_det_track/`. On the pod, `REID_EMBED_ENABLED=1` was `export`ed (not in `.env`). The live `.env` on the dev host contains **only** infra keys — **no tracker keys**. Therefore every value below resolves to the `config.py` default unless noted. (`.env.example` lists tracker keys but is a template and is never loaded — see Discrepancies.)

---

## A. Per-stage live config

| Stage | Entrypoint (`src/exp_det_track/…`) | Live knobs (value · source) |
|---|---|---|
| 1 Detect | `stage_1_detect.py::run()` | model `models/yolo26l.pt` (config.py:62); backend `yolo26` (config.py:61); `PLAYER_CONF=0.35` (config.py:65); `PLAYER_IOU=0.5` YOLO-internal NMS (config.py:66); `IMG_SIZE=1920` (config.py:67); batch = **auto** via `estimate_batch_size()` under `VRAM_CAP_GB=40`/`VRAM_SAFETY_MARGIN_GB=8` (config.py:190-191) |
| 2 NMS | `stage_2_nms.py::run()` | `NMS_IOU_THRESH=0.5` (config.py:194); `NMS_CONF_THRESH=0.35` (config.py:195); per-frame `torchvision.ops.nms` (stage_2_nms.py:37-69) |
| **2b ReID embed** | `stage_2b_embed.py::run()` | **GATED** by `REID_EMBED_ENABLED` (default False, config.py:247). When on: `REID_BACKEND=prtreid` (config.py:248); PRTreID/BPBReID HRNet-W32; `num_parts=1, embed_dim=256` (read from checkpoint config, validated by probe); input `384×128` (`REID_INPUT_H/W`, config.py:251-252); `REID_BATCH_SIZE=32` (config.py:255); `REID_MIN_BBOX_H=96` (config.py:256); `REID_USE_FP16=True` (config.py:257); weights `models/reid/prtreid-soccernet-baseline.pth.tar` + `hrnetv2_w32_imagenet_pretrained.pth`. Model freed + `empty_cache()` before Stage 3. |
| 3 Fwd track | `stage_3_track_forward.py::run()` | `BoostTracker(max_age=60, min_hits=3, iou_thresh=0.3)` from `TRACKER_MAX_AGE=60`/`TRACKER_MIN_HITS=3`/`TRACKER_IOU_THRESH=0.3` (config.py:199-201) |
| 4 Bwd track | `stage_4_track_backward.py::run()` | same tracker params as Stage 3 (reverse frame order) |
| 3+4 launch | `run.py::_run_stages_3_4_concurrent` | `CONCURRENT_TRACKER_PASSES=True` (config.py:198) → 2 concurrent OS processes; `TRACKER_N_CHUNKS=1` (config.py:213) → **single-pass path, chunk-parallel NOT engaged** |
| 5 Merge | `stage_5_merge_tracks.py::run()` | `MERGE_IOU_THRESH=0.25` (config.py:216); `MERGE_MIN_OVERLAP_RATIO=0.3` (config.py:217); Hungarian on IoU |
| 6 AFLink | `stage_6_aflink.py::run()` | Geometric stitch: `AFLINK_ENABLED=True` (config.py:220); `AFLINK_MAX_GAP_FRAMES=60` (config.py:221); `AFLINK_MAX_DIST_PX=100` (config.py:222); `AFLINK_SCORE_THRESH=0.5` (config.py:223). **Two default-OFF arm-E appearance paths at this call site** (see B): §4b VETO consumer `REID_APP_CONSUMER_ENABLED=False`/`REID_APP_SIM_FLOOR=0.9186` (config.py:276,283); **G1 arm-4b appearance-LED PROPOSER** `AFLINK_APP_LEAD_ENABLED=False`/`AFLINK_APP_STAB_GATE_PX=873.5`/`AFLINK_APP_MAX_GAP_FRAMES=60` (config.py:297,303,298). Both force-disabled when `JERSEY_MODE=True`. |
| 7 Backfill | `stage_7_backfill.py::run()` | interp **on** (`BACKFILL_INTERP_ENABLED=True`, config.py:226); kalman **on** (`BACKFILL_KALMAN_ENABLED=True`, config.py:227); redetect/optflow **off via CLI default** (see B/E); `BACKFILL_MAX_GAP_FRAMES=60` (config.py:230) |
| 8 Smooth | `stage_8_smooth.py::run()` | `SMOOTHING_METHOD=gsi` (config.py:236); `GSI_TAU=10` → kernel_len `2τ+1=21` (stage_8_smooth.py:45-50). `rts`/`spline` raise `NotImplementedError`. **Defensive dedup on `(track_id,frame_id)` after load** (highest-conf wins, loud `[Stage 8][DEDUP]` WARNING) — guards the GSI dense reindex against duplicate rows from any upstream merge; **no-op / byte-identical when the input is clean** (2026-07-05, G1 two-fix). |
| 9 Emit | `stage_9_emit.py::run()` | no tunable thresholds; computes per-track `track_confidence` weighted over original (non-synthetic) rows (stage_9_emit.py:40-72) |

**Tracker matching cascade (Stages 3/4)** — `tracker/matching.py::cascade_match`:
1. Stage A: confirmed tracks (`hit_streak ≥ min_hits`) matched first; Stage B: tentative tracks second (matching.py:290-319).
2. Cost = `1 − (HMIoU + Soft-BIoU inflation)`; Hungarian (`linear_sum_assignment`), reject cost `> 1 − iou_thresh` (matching.py:201-280).
3. Soft-BIoU constants: `_BIOU_FRAC=0.25` (buffer = 0.25·box_height), `_BIOU_SIM=0.08` (matching.py:129-135).
4. **ROCM velocity decay**: during occlusion, `vcx,vcy *= 0.85^(time_since_update)` (boosttrack.py:101-113).
5. Kalman: constant-velocity, `_STD_WEIGHT_VELOCITY=1/160` (kalman_filter.py:54).

**GMC (camera-pan compensation)** — `tracker/gmc.py::ORB_GMC`, applied to predicted Kalman cx,cy before matching (boosttrack.py:243-258):
- `ORB_GMC_ENABLED=True` (config.py:204); `ORB_GMC_DOWNSCALE=4.0` (config.py:205).
- Method: FAST detector + ORB descriptors + BFMatcher(Hamming) + `estimateAffinePartial2D` RANSAC; `n_orb_features=300`, `ransac_thresh=3.0`, `min_inliers=10` (gmc.py:62-88).

---

## B. Wired vs dormant

| Component | State | Controlled by |
|---|---|---|
| **Appearance / ReID PRODUCER (Stage 2b)** | **PRESENT but DORMANT.** Code exists (`stage_2b_embed.py`), gated off by default. Writes `stage_2b_embeddings.parquet` (per-det embedding). GPU-validated 2026-06-24: 16,176 rows, 82.95% valid, num_parts=1, embed_dim=256. **Output is unconsumed** — no downstream stage reads it yet. | `REID_EMBED_ENABLED` (config.py:247) |
| **Appearance / ReID CONSUMER — in-tracker (§3)** | **OFF — none exists.** `BoostTracker`/`Track`/`Detection` carry no embedding; matching is pure motion+IoU (boosttrack.py:53-127, matching.py). Stage 2b output not joined by Stages 3–5. | n/a (§3 of REID_BUILD_SPEC.md, not built) |
| **AFLink appearance §4b VETO consumer (V1)** | **PRESENT, default-OFF.** `stage_6_aflink.py` builds arm-E track descriptors from Stage-2b embeddings (via `reid_appearance.build_track_appearance`) and passes them into `run_aflink` as a ranking tiebreak + absolute floor-gate that VETOES motion-plausible-but-wrong geometric stitches. Floor `REID_APP_SIM_FLOOR=0.9186` (V1 Youden-J). Default-OFF ⇒ Stage-6 byte-identical to motion-only. | `REID_APP_CONSUMER_ENABLED` (config.py:276, default False); `JERSEY_MODE` force-disables |
| **AFLink appearance-LED PROPOSER (G1 / arm-4b)** | **PRESENT, default-OFF.** Additive Stage-6 pass AFTER the geometric stitch (`aflink.run_aflink_appearance_lead`): appearance PROPOSES tracklet pairs ranked by arm-E cosine ≥ floor, accepted iff cosine ≥ `REID_APP_SIM_FLOOR` AND raw-pixel GATE distance ≤ `AFLINK_APP_STAB_GATE_PX=873.5`; greedy 1:1 + chain-resolve (reuses `_greedy_assign`/`_resolve_chains`). NO neg-graph / temporal-overlap veto, NO λ-blend (X1-measured monotone-worse). Descriptors rebuilt from the POST-geometric-relabel df. X1: 92% owner-label ranking, HARM=1. Default-OFF ⇒ byte-identical. **LG1: occ-duke CC BY-NC-SA checkpoint ⇒ production-ON forbidden until #8 retrain (B9 warning fires on entry).** | `AFLINK_APP_LEAD_ENABLED` (config.py:297, default False); `AFLINK_APP_STAB_GATE_PX`, `AFLINK_APP_MAX_GAP_FRAMES`; `JERSEY_MODE` force-disables |
| **AFLink geometric scoring** | Stage-6 `score_pair()` = mean of spatial-proximity + temporal-proximity + size-consistency, on raw pixel centroids (aflink.py `score_pair`). No model. The two appearance paths above are additive/veto layers around it, not replacements. | `AFLINK_ENABLED` |
| **Negative graph (§5)** | **PRESENT but DORMANT — no consumer.** Primitive restored (`tracker/neg_graph.py`: `NegativeGraph` + `build_negative_graph`, edge when shared frames > `min_overlap`). **Imported nowhere** — built and consumed by no stage. Consumer = §3 (in-tracker re-acq) + §4 (AFLink veto) only, wired when those are built (Session-20 DECISION A; **never** Stage-5). Unit smoke: `scripts/s5_smoke_neg_graph.py` (5/5 PASS). | `NEG_GRAPH_ENABLED` (config.py, default False) |
| Chunk-parallel tracker (Stage 3+4) | **Dormant.** Code present (`stage_3_4_chunk_orchestrator/runner.py`) but `TRACKER_N_CHUNKS=1` selects the single-pass path | `TRACKER_N_CHUNKS` (config.py:213) |
| Backfill: redetect (Stage 7c) | **Dormant.** `run.py` passes `enable_redetect=run_redetect` (CLI `--enable-redetect`, default False); config key not read here | CLI flag, **not** `BACKFILL_REDETECT_ENABLED` |
| Backfill: optflow (Stage 7d) | **Dormant.** `enable_optflow=run_optflow` (CLI `--enable-optflow`, default False) | CLI flag, **not** `BACKFILL_OPTFLOW_ENABLED` |
| Smoothing: RTS / spline | **Dormant (stub).** Raises `NotImplementedError`; only GSI runs | `SMOOTHING_METHOD` (config.py:236) |
| Face/body ReID (InsightFace/AdaFace, `merge_render/`) | Separate identity pipeline, **not part of the 9-stage tracker**; weights present on disk (`adaface_ir101_webface12m.ckpt`, etc.) | out of scope here |

---

## C. Data schema (from code that writes it)

All written with `to_parquet(index=False)`. Coordinate boxes are absolute `[x1,y1,x2,y2]` (xmin/ymin/xmax/ymax).

| Output file | Columns (dtype) | Written at |
|---|---|---|
| `stage_1_detections.parquet` | frame_id i64, det_idx i64, x1/y1/x2/y2 f32, conf f32 | stage_1_detect.py:132-147 |
| `stage_2_nms_detections.parquet` | above + **nms_kept bool** | stage_2_nms.py:69,132,147 |
| `stage_2b_embeddings.parquet` | frame_id i64, det_idx i64, **embedding list\<f16\>[256]** (1×256 flattened), **part_visibility list\<f16\>[1]**, **embed_valid bool**, **embed_skip_reason str** ∈ {"", "below_min_height", "crop_oob", "model_nan"} — key `(frame_id, det_idx)` unique, row_count == nms_kept count | stage_2b_embed.py:636-675 |
| `stage_3_tracks_forward.parquet` / `stage_4_tracks_backward.parquet` | frame_id i64, **track_id i64**, x1/y1/x2/y2 f32, conf f32, **src_det_idx i64** (§8) | stage_3…:212-259 / stage_4…:235-296 |
| `stage_5_tracks_merged.parquet` | above + **box_source str** | stage_5_merge_tracks.py:356-437 |
| `stage_6_tracks_stitched.parquet` | same as stage 5 (track_ids relabeled) | stage_6_aflink.py:112-216 |
| `stage_7_tracks_backfilled.parquet` | above + **is_synthetic bool** | stage_7_backfill.py:308-329 |
| `stage_8_tracks_smoothed.parquet` | same cols as stage 7 (coords smoothed; flags preserved) | stage_8_smooth.py:123-144 |
| `stage_9_final.parquet` | above + **track_confidence f32** | stage_9_emit.py:181-204 |

**Flag/gate field semantics:**
- `nms_kept` (bool) — `True` = detection survived Stage-2 second-pass NMS (`NMS_IOU_THRESH`/`NMS_CONF_THRESH`). Stage 3/4 load only `nms_kept==True` rows (stage_2_nms.py:166).
- `box_source` (str) — provenance. Values: `"original"` (the only value through Stage 6), then in Stage 7 also `"interp"`, `"kalman"`, and (only if those sub-methods enabled) `"redetect"`, `"optflow"`. Valid set `{original, interp, kalman, redetect, optflow}` (stage_7_backfill.py:43). **CORRECTION (§8, session 19):** `"original"` is **matched-detection-only** — the tracker emits only `time_since_update==0` tracks (boosttrack.py:303-311), so every `"original"` row corresponds to a detection matched on that exact frame. There are **no tracker-coasted boxes** in the output; a coast (Kalman prediction with no matched detection) is invisible until Stage-7 backfill mints it as a synthetic `box_source=="kalman"` row. The earlier "real detection/tracker box" wording wrongly implied "original" could be a coast.
- `src_det_idx` (i64, §8) — the original per-frame `det_idx` of the detection that produced this row (from `stage_1`/`stage_2`). Threaded onto every track row Stage 3→9 so `(frame_id, src_det_idx)` exact-joins to `stage_2b_embeddings.parquet`'s `(frame_id, det_idx)` (left, many-to-one). `-1` sentinel = no source detection: i.e. every synthetic backfill row (Stage 7), and—as a loud-fail backstop—any `"original"` row that lost its index (Stage 9 logs a WARNING with frame_id/track_id; none observed in the smoke). Additive column; existing columns unchanged.
- `is_synthetic` (bool) — `True` for any backfill-generated row, `False` for real boxes. Stages 8/9 gate that this field is **unchanged byte-for-byte** downstream (stage_8_smooth.py:170-182).
- `track_confidence` (f32) — per-track constant reliability score, conf-weighted over original rows; Stage 9 gates **no NaN** (stage_9_emit.py:208-220).

---

## D. Versions / pins

- **Repo:** branch `reid`.
- **Pinned (`requirements.txt`):** ultralytics `8.4.69`; opencv-python-headless `4.10.0.84`; scipy `1.13.1`; numpy `2.2.6`; pandas `2.2.2`; pyarrow `17.0.0`.
- **torch / torchvision:** intentionally **unpinned/absent** from requirements — supplied by RunPod base image `runpod/pytorch:2.2.0-py3.10-cuda12.1.1-devel` (requirements.txt header).
- **Detector weights on disk:** `models/yolo26l.pt` (53 MB, live) and `models/yolo26l-pose.pt` (58 MB); ball `ball_best.pt`; face `adaface_ir101_webface12m.ckpt`.
- **ReID weights on disk (Stage 2b):** `models/reid/prtreid-soccernet-baseline.pth.tar` (~396 MB, Zenodo 10653453, MD5 `9633825…`) + `models/reid/hrnetv2_w32_imagenet_pretrained.pth` (~166 MB, Zenodo 10604211, MD5 `58ea12b…`). Stage 2b auto-downloads if missing.
- **ReID lib:** `prtreid` (VlSomers v1.3.1, `pip install --no-deps`). On dev box pulled `torch 2.12.1+cpu`; on pod uses base-image CUDA torch. Used **only** by Stage 2b.
- **ORB/GMC:** OpenCV 4.10 (`cv2.ORB_create`, `cv2.FastFeatureDetector_create`, `estimateAffinePartial2D`).

---

## E. Discrepancies (most important)

1. **`PLAYER_MODEL_PATH` defined in two places with different values.** `config.py:62` = `models/yolo26l.pt` (non-pose); `detection/detector_adapter.py:23` module-level default = `models/yolo26l-pose.pt` (pose). **Live path uses the config value** (`yolo26l.pt`) because `stage_1_detect.py:93` passes `make_detector(model_path=PLAYER_MODEL_PATH, …)` explicitly; the adapter default only applies if called with no model_path. Both files exist on disk.

2. **Stage-6 AFLink is NOT appearance-based** — contradicts any primer text describing it as an "appearance-based linkage model." Actual `score_pair()` is a pure geometric/temporal heuristic on raw pixel centroids (aflink.py:146-204). No embedding or CNN is loaded anywhere in Stage 6.

3. **Backfill redetect/optflow toggles in config are dead in the orchestrated run path.** `BACKFILL_REDETECT_ENABLED` / `BACKFILL_OPTFLOW_ENABLED` (config.py:228-229) are **not read** by `run.py` — Stage 7 receives `enable_redetect=run_redetect` / `enable_optflow=run_optflow`, which come only from CLI flags `--enable-redetect`/`--enable-optflow` (default False) (run.py:415-423). Setting the env vars has no effect on the standalone run.

4. **`.env.example` is stale relative to live `config.py` defaults** (it is a template, never loaded, so config wins — but it misrepresents current state):
   | Key | `.env.example` | `config.py` (live) |
   |---|---|---|
   | `TRACKER_MAX_AGE` | 30 | **60** |
   | `ORB_GMC_DOWNSCALE` | 2.0 | **4.0** |
   | `MERGE_IOU_THRESH` | 0.35 | **0.25** |
   | `AFLINK_MAX_GAP_FRAMES` | 30 | **60** |

5. **`DETECT_BATCH_SIZE=4` (config.py:63) appears unused by Stage 1** — `stage_1_detect.py` derives batch from `estimate_batch_size(img_size=IMG_SIZE)` (VRAM-driven), not this key. Set-but-likely-ignored. (Static read; not run-confirmed.)

6. **Smoothing options narrower than documented:** `SMOOTHING_METHOD` accepts `gsi`, `rts`, `spline` per docs, but `rts`/`spline` are stubs that raise `NotImplementedError` (stage_8_smooth.py:52-58). Only `gsi` is functional.

7. **`TRACKER_CONFIG=bytetrack.yaml` (config.py:79)** belongs to the legacy `track.py` path, not `exp_det_track` (which uses `BoostTracker`). Not read by the 9-stage tracker; noted in case a primer conflates the two.

Checked and found consistent: all 9 stage entrypoints/params resolve to config.py defaults (no `.env`/CLI override on this host); tracker params (`max_age/min_hits/iou_thresh`) flow config→BoostTracker unchanged; frame ingest size (1920×1080) matches `IMG_SIZE=1920`.

---

## F. Unknowns

- **`DETECT_BATCH_SIZE` actually-used?** Marked likely-ignored from static read (Stage 1 uses `estimate_batch_size()`). Resolve by: running Stage 1 on a sample clip and checking the logged batch size vs the config value (requires GPU — not run here).
- **Runtime detector instantiation (yolo26 vs yolo11 branch) and live per-frame det count** not run-confirmed. Resolve by: `python -m src.exp_det_track.run --exp-id scratch_probe --video data/raw/test_clip_300.mp4 --model-path models/yolo26l.pt --stages 1` on a GPU host, reading the `[INFO] PoseDetector loaded: backend=…` line and stage-1 row count. (Skipped: this host is CPU-only dev box; not a real ambiguity for config state.)

*Sample inputs probed (OpenCV): `data/raw/test_clip_300.mp4` and `data/raw/match_004/{input,input_2min,test_2}.mp4` are all 1920×1080 @ 25fps.*

- **Stage-5 merge orphan-count (200001+) surviving to Stage 9** — unquantified. The fwd/bwd two-pass +
  Stage-5 merge leaves backward-pass orphans (`ORPHAN_ID_START=200001`) UNMERGED; the count is reportedly
  high and is flagged as a real ID-churn driver (FINDINGS §15.3, NEXT_STEPS H2). Resolve by: grep/groupby
  `track_id >= 200001` in `stage_9_final.parquet` on `run 24-06-2026`, as a fraction of total distinct
  track_ids. **No number to be asserted until this grep runs** (evidence-gating).

# Session 16 — Stage 2b: PRTreID Embedding Precompute (§1)

**Date:** 2026-06-23  
**Branch:** reid  
**Spec:** `docs/REID_BUILD_SPEC.md` §1 only (producer; §3/§4 consumer wiring out of scope)  
**Exp:** `exp_t1000_1088` — `data/test/test_1.mp4`, 1500 frames @25fps, 16,115 NMS-kept detections

---

## What was built

### 1. `src/config.py` — REID_* block
Added 11 environment-gated config constants after `PIPELINE_FORCE_RERUN`:
- `REID_EMBED_ENABLED` (default `False`) — gating flag; flip only after probe succeeds
- `REID_BACKEND` / `REID_MODEL_PATH` / `REID_HRNET_PATH` — weight paths
- `REID_INPUT_H=384` / `REID_INPUT_W=128` — torchreid standard test resolution
- `REID_EMBED_DIM=0` / `REID_NUM_PARTS=0` — zero = read from model; set after probe
- `REID_BATCH_SIZE=32` / `REID_MIN_BBOX_H=96` / `REID_USE_FP16` / `REID_APP_MIN_TRACK_AGE`

### 2. `src/exp_det_track/stage_2b_embed.py` (new, ~450 lines)
Full producer for Stage 2b. Key logic:

**Weight download/verify** (`_verify_or_download`):
- MD5-first: if local file exists, verify MD5 before accepting; re-download on mismatch
- Loud-fail on mismatch
- Zenodo URLs and MD5s hardcoded:
  - `prtreid-soccernet-baseline.pth.tar` → record 10653453, MD5 `9633825232bc89f23a94522c5561650e` (396.3 MB)
  - `hrnetv2_w32_imagenet_pretrained.pth` → record 10604211, MD5 `58ea12b0420aa3adaa2f74114c9f9721` (165.6 MB)

**Model load** (`_load_prtreid_model`):
1. Inspect checkpoint state_dict BEFORE building model (`_infer_parts_num_from_checkpoint`):
   - `pixel_classifier.weight.shape[0] - 1 = num_parts`
   - `parts_after_pooling_dim_reduce.weight.shape[0] = embed_dim`
2. Build config via `get_default_config()`, set `bpbreid.backbone='hrnet32'`, `parts_num`, `dim_reduce_output`
3. `build_model(name='bpbreid', loss='part_based', pretrained=False, ...)`
4. `load_pretrained_weights(model, ...)` — role/team/id heads discarded (expected, logged as warning not error)
5. Probe forward pass: confirms `out[0]['parts'].shape = (1, K, D)` matches inferred dims
6. Logs `.env` pin lines: `REID_NUM_PARTS=K REID_EMBED_DIM=D`

**Batch inference** (`_flush_batch` inside `run()`):
- Direct resize (stretch, NOT pad) to `REID_INPUT_H × REID_INPUT_W`, BGR→RGB /255.0, ImageNet norm
- Batch forward → `out[0]['parts']` = `[B, K, D]`, `out[1]['parts']` = `[B, K]`
- NaN check per sample (loud log + `embed_valid=False` if NaN)
- FP16 cast if `REID_USE_FP16=True` before writing

**Output parquet** (`stage_2b_embeddings.parquet`):
| col | type | description |
|-----|------|-------------|
| `frame_id` | i64 | 0-based video frame index |
| `det_idx` | i64 | index into stage_2 NMS-kept detections for this frame |
| `embedding` | list\<f16\> | `NUM_PARTS × EMBED_DIM` flattened |
| `part_visibility` | list\<f16\> | `NUM_PARTS` visibility scores |
| `embed_valid` | bool | False if crop below `REID_MIN_BBOX_H` or NaN in embedding |
| `embed_skip_reason` | str | empty string if valid; "short_bbox" or "nan_embedding" if not |

**Skip logic** (min-height gate):
- Bboxes with `(y2-y1) < REID_MIN_BBOX_H=96px` get `embed_valid=False, embed_skip_reason="short_bbox"`
- At `REID_MIN_BBOX_H=96`: ~82% of detections pass (from frame 0-1499 height distribution analysis)

**VRAM management**:
- Model loaded once per `run()` call, freed + `torch.cuda.empty_cache()` before returning
- Stage 2b is gated to run BEFORE Stages 3+4 (chunk-parallel tracker) so both can coexist in VRAM

### 3. `src/exp_det_track/run.py` — Stage 2b wiring
- Separate `_STAGE_2B_OUTPUT_FILE = "stage_2b_embeddings.parquet"` constant (NOT inserted into `_STAGE_OUTPUT_FILES[2]` to avoid shifting stage 3–9 index references)
- Stage 2b block inserted between Stage 2 (NMS) and Stages 3+4 (tracker)
- Three paths: run (enabled + no ckpt), skip-ckpt (enabled + ckpt), skip-disabled
- `--force` deletion updated to include `_STAGE_2B_OUTPUT_FILE`

### 4. `src/exp_det_track/utils.py` — schema registration
Added `"stage_2b"` entry to `STAGE_SCHEMAS`.

### 5. `.env.example` — REID_* documentation block
Added documented defaults for all 11 REID_* keys.

### 6. `scripts/setup_reid_weights.py` (new)
Standalone setup script for RunPod / new pod setup:
- `pip install prtreid` if not present (with CUDA-torch preservation note)
- Download + MD5 verify both Zenodo checkpoints
- Probe BPBreID model, print `.env` pin lines
- `--skip-probe` flag for download-only on CPU-only machines

---

## Bugs fixed during this session

### Critical: `_STAGE_OUTPUT_FILES` index shift
Initial implementation inserted `stage_2b_embeddings.parquet` at position `[2]` in `_STAGE_OUTPUT_FILES`, shifting all stage 3–9 indices. Fix: separate `_STAGE_2B_OUTPUT_FILE` constant.

### Critical: prtreid install nuked CUDA torch
`pip install git+https://github.com/VlSomers/prtreid.git` upgraded `torch 2.5.1+cu121` → `torch 2.12.1+cpu` (PyPI resolved higher base version than CUDA wheel). Fix: reinstall `torch==2.2.0+cu121` from CUDA wheel index after prtreid install.

### Wrong prtreid model API (original draft)
Original `_load_prtreid_model` used `prtreid.build_model(name='hrnet32', ...)` (wrong name) and assumed tensor return from `forward()`. Correct API:
- Model name is `'bpbreid'`, built via `build_model(name='bpbreid', loss='part_based', config=cfg)`
- `forward()` returns `(embeddings_dict, visibility_dict, ...)` where both are `dict` with key `'parts'`
- `embeddings_dict['parts']` → `[N, K, D]`, `visibility_dict['parts']` → `[N, K]`
- Config built via `get_default_config()` (yacs CfgNode)

---

## Pending (as of session end)

| Item | Status | Notes |
|------|--------|-------|
| HRNet download + MD5 | **DONE** | `hrnetv2_w32_imagenet_pretrained.pth` — MD5 `58ea12b0420aa3adaa2f74114c9f9721` ✓ |
| PRTreID checkpoint download | in-progress | `prtreid-soccernet-baseline.pth.tar` (396.3 MB) |
| torch 2.2.0+cu121 reinstall | in-progress | prtreid install corrupted torch; restoring to match RunPod base image |
| Model probe (confirm NUM_PARTS/EMBED_DIM) | pending | Requires torch + PRTreID checkpoint |
| Stage 2b run on `exp_t1000_1088` | pending | Requires probe first; flip `REID_EMBED_ENABLED=True` only after |
| Parquet acceptance validation | pending | §1 acceptance criteria: row count, embedding dim, valid %, VRAM |

---

## Notes for next session

1. **Torch-after-prtreid**: Always reinstall CUDA torch AFTER prtreid install: `pip install torch==2.2.0+cu121 torchvision==0.17.0+cu121 --index-url https://download.pytorch.org/whl/cu121`. Add `--no-deps` to prtreid install to avoid this (or pin torch in a constraints file).

2. **Parts_num from checkpoint**: **CONFIRMED num_parts=1** (single foreground body embedding — not multi-part). The SoccerNet baseline is a 1-part BPBreID model, not 5-body-part as initially assumed. Checkpoint embedded config has `masks.parts_num=1`.

3. **EMBED_DIM**: **CONFIRMED embed_dim=256** (not 512). `dim_reduce_output=256` from embedded config. `parts_after_pooling_dim_reduce.layers.0.weight: (256, 1920)` confirms dim reduction from 1920 (HRNet-W32 feature) to 256.

4. **learnable_attention_enabled=False** for this checkpoint. My implementation had this wrong (set to True); fixed to read from embedded config.

5. **Architecture read strategy**: Implementation now reads embedded yacs `CfgNode` from `ckpt['config']` as primary source (authoritative). State_dict key inspection is a fallback. For future checkpoints with different architectures (e.g. 5-part BPBreID), the code adapts automatically.

4. **RunPod setup flow**: `git pull` → `python scripts/setup_reid_weights.py` → update `.env` with probe output → `python -m src.exp_det_track.run --exp-id <id> --video data/test/test_1.mp4`.

5. **Consumer wiring (§3/§4)**: Out of scope for this session. Stage 2b output is a standalone parquet; consumer wiring for appearance gating in BoostTrack++ is §3 work.

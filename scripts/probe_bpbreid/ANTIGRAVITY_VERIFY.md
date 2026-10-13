# ANTIGRAVITY VERIFICATION PROMPT — §13 BPBReID interim probe

Hand this to Antigravity to independently verify the Claude Code §13 probe. The
probe is THROWAWAY and ISOLATED: all code under `scripts/probe_bpbreid/`, all
outputs under `data/experiments/run 24-06-2026/probe_bpbreid/`. It must NOT have
edited anything under `src/`, `src/config.py`, or any pipeline stage. Run
everything with the prtreid venv: `.venv/Scripts/python.exe`.

## 0. Isolation audit (must pass first)
- `git status` / `git diff --stat` must show **zero** modifications under `src/`.
  New untracked files are only under `scripts/probe_bpbreid/`,
  `data/experiments/run 24-06-2026/probe_bpbreid/`, the report under
  `docs/data/changes/`, and the decision-log append. If `src/` changed → FAIL.
- Confirm the two checkpoints exist and are non-trivial:
  - `models/reid/bpbreid_dukemtmcreid_hrnet32_10669.pth` (~455 MB)
  - `models/reid/bpbreid_occluded_duke_hrnet32.pth` (~472 MB)

## 1. Independent part-structure confirmation
Load each checkpoint's embedded yacs config (reuse
`stage_2b_embed._infer_arch_from_checkpoint`) and confirm — do NOT trust the
report's numbers, read them yourself:
- Arm B (Duke-MTMC): `parts_num == 5`, `dim_reduce_output == 512`,
  `parts_names == [head, upper_arms_torso, lower_arms_torso, legs, feet]`,
  `test_embeddings == ['bn_foreg','parts']`, `testing_binary_visibility_score == True`,
  `data.height/width == 384/128`.
- Arm C (Occluded-Duke): `parts_num == 8` (NOT 5 — left/right split),
  `dim_reduce_output == 512`, 8 part names, same test transform.
- Probe-forward a zeros tensor `(1,3,384,128)` through each; assert
  `embeddings['parts']` is `(1,K,D)` and `visibility['parts']` is `(1,K)` with the
  K above. If C is not 8 → re-open; the report claims 8.

## 2. Transform fairness
Confirm the TEST transform per arm is stretch-resize to 384×128 + ImageNet norm
(the `rc`/`re` in `data.transforms` are TRAIN-only augmentations and must NOT be
applied at test). All three arms therefore share identical crops; only the model
swaps. If the probe padded or applied rc/re at test → FAIL (unfair).

## 3. Reproduce arm A (sanity that the harness == canonical B2)
Re-run `scripts/probe_bpbreid/run_probe.py` (or just its model-independent part).
Arm A (1-part, full frames) MUST reproduce the canonical post-§8 B2:
`occ_split == 35`, `coverage == 29/35`, `true_mean == 0.8618`,
`rand_mean == 0.8143`, `AUC == 0.6606`, `best_f1_thr == 0.92`. If it does not,
the event set / key-join / seed drifted → the A/B/C comparison is invalid.

## 4. Visibility-weighting fidelity
Confirm `probe_lib.part_visibility_sim` mirrors prtreid's own test distance
(`metrics/distance._compute_distance_matrix_using_bp_features_and_masks`, 'mean'
combine) under `testing_binary_visibility_score=True`:
- per-part visibility binarized at `mask_filtering_threshold = 0.5`,
- a part contributes only if BOTH samples are visible (mutual mask),
- similarity = mean of per-part cosine over mutually-visible parts (None if no
  mutually-visible part). No invented formula, no continuous re-weighting.

## 5. Re-derive the verdict
From `probe_bpbreid/abc_comparison.csv` + `probe_summary.json`, confirm the
PASS/FAIL call per arm against the bar **AUC > 0.6606 AND true_mean > 0.8618**.
Re-state plainly. Reminder: this is decision-informing only — it does NOT replace
§9's owner ship-gate and does NOT gate §4a.

## 6. Spot-check the visual proof
Open 2–3 PNGs in `probe_bpbreid/visual_proof/`. For the hard NEGATIVE panels
(co-present look-alikes), check whether arm B/C similarity is lower than arm A's
1-part cosine where the report claims separation. Sanity that the annotated
numbers match `visual_proof/index.csv`.

## 7. Caveats to keep in the hand-back
- n is small (29 true pairs); AUC at n=29 is noisy.
- Arm B (Duke) is HOLISTIC (non-occluded) training → under-tests occlusion;
  arm C (Occluded-Duke) is the occlusion-trained contrast.
- Both B/C are pedestrian-domain, OUT-OF-DOMAIN for casual-clothing football.
- B/C aggregate over a ≤12-frame/track subsample (CPU budget); arm-A-sampled is
  reported alongside arm-A-full as the fair-frame control — confirm they agree.

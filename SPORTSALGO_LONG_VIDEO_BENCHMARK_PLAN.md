# SportsAlgo — Long-Video Benchmark Plan (Phase 10)

**Status:** plan and tooling only. No long-video run was started in Phase 9B.

**Purpose:** measure whether the existing pipeline, workflow, review UI and outputs stay correct and usable as video
duration grows, using the same code, models and thresholds as today.

**What this plan measures, and what it does not:**

- It measures **operational readiness**: completion, runtime, resources, artifact integrity, review-queue scale and
  UI responsiveness.
- It does **not** measure recognition accuracy. That needs the independent, frozen ground-truth evaluation in §8.

## 1. Progressive duration checkpoints

Run the checkpoints in order. Go to the next only when the previous one passes its exit criteria (§6).

| Checkpoint | Source duration | Purpose |
|---|---|---|
| C0 | ≈ 1–2 min (existing Night Trial 4: 103.4 s) | Baseline, already measured (`logs/benchmark_snapshot_nt4.json`). |
| C1 | 5 min | First long clip; checks that the timestamp index and Stage 1–9 scale. |
| C2 | 15 min | Evidence, reconciliation and grouping scale; review queue size. |
| C3 | 30 min | Resource ceiling (GPU memory, disk), render duration, dashboard latency. |
| C4 | 45 min (one half) | Realistic operating unit. |
| C5 | 90 min (full match) | Full-match feasibility. Attempt only if C4 passes with margin. |

**Choosing the clips:**

- Use a contiguous excerpt of one real recording for each checkpoint, cut losslessly (stream copy, no re-encode).
  This keeps the codec, frame rate and variable-frame-rate behaviour of the original.
- Record the source SHA-256 and the cut times.

## 2. Required metrics per run (benchmark schema 1.0.0)

**Capture.** Run `scripts/benchmark_snapshot.py`, or call `GET /matches/{m}/jobs/{job}/diagnostics`, after each run.
Fields not recorded by the system stay `NOT_MEASURED`.

**Externally sampled values.** Attach these with the script flags, each labelled with its source:

- end-to-end wall clock;
- peak CPU RAM;
- frontend timings from the browser harness.

| Group | Field | Source |
|---|---|---|
| Input | duration, frame count, resolution, nominal fps, SHA-256 | video metadata |
| Media clock | status (`DECODER_PTS_VERIFIED` / `NOMINAL_FPS_UNVERIFIED`), classification (CFR / VFR) | timestamp index |
| Detection | total detections | `tracking_metrics.json` |
| Tracking | Stage 9 tracklets, final track count, synthetic-backfill % | Stage 9, metrics |
| Evidence | eligible / ineligible | evidence manifest |
| Timing | per-stage seconds (Stages 1–9, overlay); identity-job wall clock; CV total | CV stage timer; identity job records |
| Reconciliation | candidate relationships, selected relationships, decision counts | proposal run summary |
| Proposals | groups, machine-associated tracklets, unresolved reasons | proposal run summary |
| Historical retrieval | retrieval-path counts (experimental profiles only) | proposal run |
| Renders | render total seconds, output bytes, duration | render provenance |
| Resources | peak GPU memory (CV worker); **peak CPU RAM: external sampler required** | worker metrics / sampler |
| Review | pending group reviews, active canonical identities | analytics |
| Frontend | shell, first content, overview, analytics, review queue, first crop, playable video | `e2e/phase9b.e2e.mjs` scenario P |
| Recognition | **NOT_MEASURED** (see §8) | — |

**Peak CPU RAM sampler.** The CV worker does not record CPU memory. Phase 10 must add an external sampler: poll the
working set of the worker process tree every second and keep the maximum. Store its output beside the snapshot and
pass it with `--peak-cpu-ram-mb`.

## 3. Reproducibility rules

1. **Isolated store per run.** Use a fresh scratch store per checkpoint (`SPORTSALGO_DATA_ROOT`). Never use
   `data/sportsalgo_local` for benchmark runs.
2. **Pinned versions.** Record the git SHA, the model checkpoint hashes (Swin ×3, YOLO), `effective_config.json` and
   the processing and grouping profiles.
3. **No changes during the series.** Model, threshold and code changes are not allowed. A change starts a new series.
4. **Conservative default.** Run each checkpoint with the conservative default profile (`APPEARANCE_ONLY`,
   EXPLORATORY grouping). Run experimental profiles only as separate, labelled rows.
5. **Two runs.** Run each checkpoint twice. Report both values and the spread; do not average away failures.
6. **Machine state.** Record the GPU model and driver, free disk, and other GPU load. One run at a time; the GPU lock
   is shared.

## 4. Resource monitoring

| Resource | How to monitor | Stop condition |
|---|---|---|
| GPU memory | Recorded by the worker; also `nvidia-smi --query-gpu=memory.used --format=csv -l 1` | Above 95 % of device memory, or an OOM |
| CPU RAM | External working-set sampler | Above 90 % of system memory, or swapping |
| Disk | Free space before and after; store size per stage | Below 2 GiB free (the preflight threshold) |
| Time | Per-stage timer; external wall clock | Longer than 3 × the previous checkpoint per minute of video, without explanation |

## 5. Failure and interruption handling

- **Failures.** A failed stage is reported with its code (workflow `failure.code`).
  - Retry it once with **Retry from failed stage**.
  - Record both attempts. Never delete a failed run's artifacts before recording them.
- **Interruptions.** Do at least one deliberate interruption per series, at C2: stop the backend during evidence
  generation, then restart it. Verify all of the following:
  - recovery from the job ownership lock;
  - checkpoint reuse, with checksum, fingerprint and crop-hash verification;
  - no duplicated authoritative events.
- **Torn files.** A torn audit tail or a torn disposition journal blocks writes until the explicit quarantine step.
  Report it; never hand-edit those files.
- **Stale artifacts.** A STALE proposal run or video is re-run explicitly and recorded as a separate row.

## 6. Exit criteria per checkpoint (operational)

All of these must hold:

- the workflow completes, possibly after one recorded retry;
- every artifact passes integrity checks, and every render is verified against the source frame count;
- the media clock is verified, or explicitly flagged NOMINAL;
- read-only GETs stay side-effect free, checked by a file-hash comparison of the store;
- a complete export (`tracklet_mapping`, all pages, one fingerprint) succeeds;
- the review queue and analytics load in the browser without console errors;
- latencies are recorded.

Recognition quality is **not** an exit criterion.

## 7. Dataset separation

- **Benchmark clips are operational test data.** Do not use them to tune thresholds, profiles or models.
- **Separate recordings.** Ground-truth recordings used for evaluation (Phase 7C FROZEN revisions) must not overlap
  with clips used for any tuning. List the source recordings per role in `dataset_roles.json`.
- **Real-footage decisions.** Review decisions on real footage during benchmarking are allowed only when a human makes
  them deliberately. Scripts never make them, and they are recorded as normal audit events.

## 8. Independent recognition-quality evaluation

Recognition quality is reported only from the evaluation framework (`evaluation.py`):

- **Ground truth:** FROZEN, blind-annotated revisions. Annotation stays blind to predictions.
- **Predictions:** frozen before evaluation.
- **Metrics:** by gap stratum (0–2 … > 30 s; 15–20 s is the primary target), reported as tracklet-level and
  player-level re-identification, with false merges and false splits shown separately.
- **Partial ground truth:** on pilot or partial ground truth the framework reports `INSUFFICIENT_GROUND_TRUTH`. That
  result is not a measurement.

Until such an evaluation exists for long videos, every benchmark report states **real-match recognition accuracy:
NOT_MEASURED**.

## 9. Execution instructions (per checkpoint)

1. **Prepare the clip.** Cut it and record its SHA-256 and cut times. Create a scratch store and a match, then upload
   the clip.
2. **Start processing.** Start the resource samplers, then start the workflow from the Video processing page with the
   default profile. Record the start time.
3. **Wait for completion.** Wait for COMPLETED (or retry once).
4. **Collect the results.**
   - Stop the samplers.
   - Run
     `python scripts/benchmark_snapshot.py --data-root <store> --match <m> --wall-clock-seconds <s> --peak-cpu-ram-mb <mb> --out <file>`.
   - Run the browser harness timing scenario (P) against the run's store, and attach the results with
     `--frontend-json`.
5. **Check the outputs.** Check the exit criteria (§6), then archive the snapshot, the sampler logs and the browser
   results outside Git.

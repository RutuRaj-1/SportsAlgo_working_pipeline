# §13 BPBReID probe — SESSION RESUME (pause 2026-06-26 night)

Pin this and say "@SESSION_RESUME continue" to pick up.

## State: COMPLETE + one clean-label re-test done. All deliverables written, uncommitted.
- Env: `.venv/Scripts/python.exe` (CPU-only torch; the ONLY env with prtreid). No GPU torch.
- Isolation held: ZERO edits to `src/`. All probe code under `scripts/probe_bpbreid/`,
  outputs under `data/experiments/run 24-06-2026/probe_bpbreid/`.
- Checkpoints on disk: `models/reid/bpbreid_dukemtmcreid_hrnet32_10669.pth` (B, 5-part),
  `models/reid/bpbreid_occluded_duke_hrnet32.pth` (C, 8-part).

## THE operative finding (report §10 — overrides the §6-7 geometric-B2 verdict)
Geometric B2 labels are CORRUPTED (owner confirmed: some "true pairs" = different players,
some "negatives" = same player). On the owner-verified RED-player cohort, clean labels:
- Same-kit RED1 vs RED2 (two diff players, identical kit): **1-part A AUC 0.766 (16/16 overlap,
  fails) ; 5-part B AUC 1.000 ; 8-part C AUC 1.000 (0/16 overlap, perfect)**.
- Mechanism: global pooling drowns subtle cues in the shared kit; per-part embeddings let
  head/legs/feet speak. Part-STRUCTURE is the lever (B≈C → occlusion-training adds nothing here).
- => POSITIVELY de-risks §9 (architecture is the lever, even out-of-domain).

Owner-verified ids: RED1={4,14,99,149}, RED2={13,68,139,174}, RED3solo={90},
ORANGE-vest(one player)={54,74,143,156,200008,200027}, {9}=solo.
Numbers: `data/.../probe_bpbreid/red_test/red_separation_results.json` + `sim_{A,B,C}.csv` +
`heatmap_{A,B,C}.png` + `crops/`.

## OPEN threads (pick up here)
1. **Harden the test (owner offered labels):** if owner labels more identities / more fragments
   incl. occluded crops, rerun within-vs-between AUC on the bigger set. Re-use `red_matrix.py`
   logic; just extend the `ID={...}` map (it's inline in the analysis snippets / red_matrix).
2. ~~Render a clean RED1-vs-RED2 before/after figure~~ **DONE** →
   `data/.../probe_bpbreid/red_test/FIGURE_red_samekit.png` (gen by `red_figure.py`).
3. **Methodology flag (important):** the post-§8 B2 baseline (AUC 0.6606) rests on the SAME
   geometric pseudo-labels → likely understates all arms. Recommend replacing the geometric
   predecessor/successor heuristic with an owner-labelled identity set BEFORE B2 gates §9 or sets
   the §4b appearance floor. Logged as OPEN in report §10 + decision-log.

## How to re-run anything
- Full A/B/C probe (~31 min CPU): `.venv/Scripts/python.exe scripts/probe_bpbreid/run_probe.py`
- B-vs-C per-part panels: `.../python.exe scripts/probe_bpbreid/visual_bc.py`
- Red cohort detect + sheet: `.../python.exe scripts/probe_bpbreid/red_test.py`
- Red sim matrices + heatmaps + crops: `.../python.exe scripts/probe_bpbreid/red_matrix.py`
- NOTE: import torch BEFORE pandas or torch c10.dll fails (WinError 1114). Scripts already do.

## Docs to read first on resume
- Report: `docs/data/changes/2026-06-26_session23_bpbreid_probe.md` (HEADLINE + §10 operative).
- Decision-log: last 2 entries (22:15 superseded by 23:05 correction).
- NEXT_STEPS #7 (updated POSITIVE). Antigravity verify prompt: `ANTIGRAVITY_VERIFY.md`.

"""
S1-FIX C3 — the real no-regression gate for the Stage-5 dedup (spec §3 C3).

Re-runs stages 5→9 twice from the SAME run_test1_base stage_3/stage_4 seed — once with the dedup
OFF, once ON — through the CURRENT default config (geometric AFLink ON; appearance/crop-gate/neg-graph
OFF, exactly the X4 substrate). The only difference between the two runs is STAGE5_DEDUP_ENABLED, so
any downstream delta is exactly what the dedup buys.

Removing duplicate (frame,det) assignments should be NEUTRAL-OR-BETTER on fragmentation and must not
introduce false merges. Acceptance:
  * frags-per-true-player (mean) ON <= OFF          (neutral-or-better; a rise means the tie-break
                                                      dropped the wrong copy → STOP and report)
  * NONE false-merge (HARM proxy)   ON <= OFF        (dedup must not create a merge the owner rejected)

Reuses the X4 metric harness (scripts/ablation_fwd_only.py): owner pairs, base_dets, det_to_track,
coverage/frag/none metrics — the same X4-config-comparable metrics the spec names (score_labels.py is
substrate-fixed and % invalid per-config; X4 established frags/player + NONE as the comparison metrics).

Run:  .venv/Scripts/python.exe scripts/s_stage5_dedup_c3.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import pandas as pd

import src.exp_det_track.stage_5_merge_tracks as _s5
import src.exp_det_track.stage_6_aflink       as _s6
import src.exp_det_track.stage_7_backfill     as _s7
import src.exp_det_track.stage_8_smooth       as _s8
import src.exp_det_track.stage_9_emit         as _s9
from src.exp_det_track.utils import get_checkpoint_dir

# Reuse the X4 metric harness verbatim (owner labels + frags/player + NONE false-merge).
from scripts.ablation_fwd_only import (
    BASE_EXP, VIDEO, MODEL,
    owner_pairs, base_track_dets, det_to_track,
    coverage_metrics, frag_per_player, none_false_merge,
)

OFF_EXP = "s1fix_c3_off"
ON_EXP = "s1fix_c3_on"


def _seed_and_run(exp_id: str, dedup: bool) -> Path:
    d = get_checkpoint_dir(exp_id)
    for name in ("stage_3_tracks_forward.parquet", "stage_4_tracks_backward.parquet"):
        shutil.copy2(BASE_EXP / name, d / name)
    print(f"\n{'='*70}\n[run] stages 5→9 on exp_id={exp_id}  (STAGE5_DEDUP_ENABLED={dedup})\n{'='*70}")
    _s5.run(exp_id=exp_id, force_rerun=True, dedup_enabled=dedup)
    _s6.run(exp_id=exp_id, force_rerun=True)
    _s7.run(exp_id=exp_id, force_rerun=True, video_path=str(VIDEO), model_path=str(MODEL),
            enable_optflow=False)
    _s8.run(exp_id=exp_id, force_rerun=True, method="gsi")
    _s9.run(exp_id=exp_id, force_rerun=True)
    return d / "stage_9_final.parquet"


def main() -> None:
    off_s9 = _seed_and_run(OFF_EXP, dedup=False)
    on_s9 = _seed_and_run(ON_EXP, dedup=True)

    real, none = owner_pairs()
    base_dets = base_track_dets()
    off_map, on_map = det_to_track(off_s9), det_to_track(on_s9)

    off_cov, on_cov = coverage_metrics(off_s9), coverage_metrics(on_s9)
    off_frag = frag_per_player(real, base_dets, off_map)
    on_frag = frag_per_player(real, base_dets, on_map)
    off_harm = none_false_merge(none, base_dets, off_map)
    on_harm = none_false_merge(none, base_dets, on_map)

    out = dict(
        owner_labels=dict(n_real=len(real), n_none=len(none)),
        dedup_off=dict(**off_cov, **off_frag, **off_harm),
        dedup_on=dict(**on_cov, **on_frag, **on_harm),
    )
    print("\n\n" + "=" * 78)
    print("  S1-FIX C3 — DEDUP OFF vs ON (stages 5→9)")
    print("=" * 78)
    print(json.dumps(out, indent=2, default=str))

    rows = [
        ("final track (ID) count",         off_cov["final_tracks"],    on_cov["final_tracks"]),
        ("total rows (boxes)",             off_cov["total_rows"],      on_cov["total_rows"]),
        ("original detections retained",   off_cov["orig_boxes"],      on_cov["orig_boxes"]),
        ("frames covered",                 off_cov["frames_covered"],  on_cov["frames_covered"]),
        ("owner true-player components",   off_frag["n_components"],   on_frag["n_components"]),
        ("frags/player (mean)",            off_frag["frag_mean"],      on_frag["frag_mean"]),
        ("frags/player (median)",          off_frag["frag_median"],    on_frag["frag_median"]),
        ("frags/player (max)",             off_frag["frag_max"],       on_frag["frag_max"]),
        ("components fully in 1 track",    off_frag["unified_1trk"],   on_frag["unified_1trk"]),
        ("NONE false-merge (HARM proxy)",  f"{off_harm['none_false_merge']}/{off_harm['none_usable']}",
                                           f"{on_harm['none_false_merge']}/{on_harm['none_usable']}"),
    ]
    print("\n" + f"  {'METRIC':<34}{'DEDUP-OFF':>12}{'DEDUP-ON':>12}")
    print("  " + "-" * 58)
    for name, a, b in rows:
        print(f"  {name:<34}{str(a):>12}{str(b):>12}")

    # --- Acceptance ---
    frag_ok = on_frag["frag_mean"] <= off_frag["frag_mean"]
    harm_ok = on_harm["none_false_merge"] <= off_harm["none_false_merge"]
    print("\n" + "=" * 78)
    print(f"  frags/player (mean)  OFF {off_frag['frag_mean']} → ON {on_frag['frag_mean']}   "
          f"[{'PASS' if frag_ok else 'FAIL — REGRESSION, STOP'}]  (ON must be <= OFF)")
    print(f"  NONE false-merge     OFF {off_harm['none_false_merge']} → ON {on_harm['none_false_merge']}   "
          f"[{'PASS' if harm_ok else 'FAIL — new false merge, STOP'}]  (ON must be <= OFF)")
    print("=" * 78)

    (_REPO / "data" / "experiments" / "s1fix_c3_results.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"\n[done] wrote data/experiments/s1fix_c3_results.json")
    sys.exit(0 if (frag_ok and harm_ok) else 1)


if __name__ == "__main__":
    main()

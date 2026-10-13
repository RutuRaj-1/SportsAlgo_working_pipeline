#!/usr/bin/env python
"""Pod pre-flight for the Phase-2 consolidation runbook. Read-only; changes nothing.

Run ON THE POD, from /workspace/football_vision:
    python scripts/pod_preflight.py

Verifies (a) the reconciled Phase-1 defaults are live, (b) the redetect removal landed with no dangling
imports, (c) the 1b lever-log + score_labels arm parameterisation are present, (d) the swin6 weights and
clip exist. Exits 1 on any failure — if this FAILs, do not start the campaign.
"""
from __future__ import annotations
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FAILS: list[str] = []


def check(ok: bool, label: str, detail: str = "") -> None:
    print(f"  {'OK  ' if ok else 'BAD '} {label}{'' if ok else '   <-- ' + detail}")
    if not ok:
        FAILS.append(label)


print("\n=== 1. RECONCILED DEFAULTS (must match the validated 4.071 stack) ===")
import src.config as c

expected = {
    "REID_BACKEND": "bpbreid_swin6_from_test2",   # CROSS-SPLIT: test1 clip <- from_test2
    "TRACKER_MAX_AGE": 20,
    "TRACKER_ORU_ENABLED": True,
    "STAGE6_MULTICUT_ENABLED": True,              # required for 4.071
    "REID_APP_UNMASKED_FALLBACK": True,           # Part-A, required for 4.071
    "REID_INTRACK_VETO_ENABLED": False,           # net-negative
    "AFLINK_GEOM_REQUIRE_APP": False,             # Lever-2, measured in Phase 2
    "REID_APP_CONSUMER_ENABLED": True,
    "AFLINK_APP_LEAD_ENABLED": True,
    "STAGE5_DEDUP_ENABLED": True,
    "AFLINK_ENABLED": True,
    "REID_EMBED_ENABLED": True,
    "JERSEY_MODE": False,                         # True force-disables ALL appearance
    "REID_EMBED_MODE": "all",                     # "sampled" changes the producer off-baseline
}
for k, v in expected.items():
    got = getattr(c, k, "<MISSING>")
    check(got == v, f"{k} = {got}", f"expected {v}")

print("\n=== 2. BASELINE KNOBS (must be at the byte-identical starting point) ===")
baseline = {
    "REID_MIN_BBOX_H": 96,
    "REID_RESIZE_ASPECT_PRESERVE": False,
    "REID_CROP_CONTEXT_MARGIN": 0.0,
    "REID_CROP_SELECT_WS": False,
    "REID_CROP_GATE_ENABLED": False,
    "STAGE5_APP_VETO_ENABLED": False,
    "REID_CROP_GATE_BACKGROUND_ENABLED": False,
    "ORB_GMC_DOWNSCALE": 4.0,
    "LEVER_LOG_ENABLED": False,                   # Job 5 turns this ON explicitly
    "TRACKER_N_CHUNKS": 1,                        # do NOT raise: chunking changes the partition
}
for k, v in baseline.items():
    got = getattr(c, k, "<MISSING>")
    check(got == v, f"{k} = {got}", f"expected {v}")

print("\n=== 3. DERIVED FLOORS (computed, not tunable) ===")
for k, v in {"REID_APP_SIM_FLOOR": 0.9098, "MULTICUT_FLOOR": 0.95, "REID_APP_UNMASKED_FLOOR": 0.95}.items():
    got = getattr(c, k, None)
    check(got == v, f"{k} = {got}", f"expected {v}")

print("\n=== 4. REDETECT REMOVAL (1i) ===")
check(not hasattr(c, "BACKFILL_REDETECT_ENABLED"), "BACKFILL_REDETECT_ENABLED removed from config",
      "stale config.py on pod")
check(not Path("src/exp_det_track/postprocess/backfill_redetect.py").exists(),
      "backfill_redetect.py deleted", "stale file still on pod")

print("\n=== 5. ALL PIPELINE MODULES IMPORT (catches dangling redetect imports) ===")
for m in [
    "src.exp_det_track.run",
    "src.exp_det_track.stage_2b_embed",
    "src.exp_det_track.stage_3_track_forward",
    "src.exp_det_track.stage_4_track_backward",
    "src.exp_det_track.stage_5_merge_tracks",
    "src.exp_det_track.stage_6_aflink",
    "src.exp_det_track.stage_7_backfill",
    "src.exp_det_track.stage_8_smooth",
    "src.exp_det_track.stage_9_emit",
    "src.exp_det_track.postprocess.aflink",
    "src.exp_det_track.postprocess.multicut",
    "src.exp_det_track.postprocess.reid_appearance",
    "src.exp_det_track.postprocess.crop_gate",
]:
    try:
        importlib.import_module(m)
        check(True, m)
    except Exception as exc:
        check(False, m, f"{type(exc).__name__}: {exc}")

print("\n=== 6. PHASE-1 FEATURES PRESENT ===")
try:
    sl = importlib.import_module("scripts.probe_bpbreid.score_labels")
    check(sl.SWIN_ARM == "armG_swin6_from_test2", f"score_labels SCORE_LABELS_ARM param (default={sl.SWIN_ARM})",
          "stale score_labels.py — a sweep would report IDENTICAL numbers (D7)")
except Exception as exc:
    check(False, "score_labels imports", f"{type(exc).__name__}: {exc}")
check(hasattr(c, "LEVER_LOG_ENABLED"), "1b lever log present (LEVER_LOG_ENABLED)", "stale config.py")
check(Path("scripts/run_stage2b_arm.py").exists(), "run_stage2b_arm.py present (needed for the H sweep)")

print("\n=== 7. ASSETS ===")
for p, why in [
    ("models/reid/swin6_from_test2_390549449.pth.tar", "swin6 weights — Stage-2b loud-fails without them"),
    ("data/test/test_1.mp4", "the clip"),
    ("data/experiments/stage2b_arms_2026-06-28/run_test1_base/pipeline/stage_2_nms_detections.parquet",
     "shared NMS dets — the arm sweep seeds from these"),
    ("data/experiments/stage2b_arms_2026-06-28/run_test1_base/pipeline/stage_9_final.parquet",
     "fixed partition score_labels reads"),
    ("data/experiments/stage2b_arms_2026-06-28/visual_inspect/owner_labels.json",
     "the 112 owner labels — score_labels dies without them"),
]:
    check(Path(p).exists(), p, why)

print("\n" + "=" * 70)
if FAILS:
    print(f"PREFLIGHT: *** FAIL ({len(FAILS)}) — DO NOT START THE CAMPAIGN ***")
    for f in FAILS:
        print(f"   - {f}")
    sys.exit(1)
print("PREFLIGHT: PASS — safe to run the baseline.")
print("Next:  python -m src.exp_det_track.run --exp-id p2_base --video data/test/test_1.mp4 --force")
print("Then:  python scripts/pod_frags.py p2_base      # must print 57 / 4.071")

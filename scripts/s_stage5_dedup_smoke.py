"""
S1-FIX Stage-5 per-detection dedup smoke — the fix for the 1,995 duplicate
(frame_id, src_det_idx) assignments the S1 audit measured (FINDINGS §30.1).

Tags: DECISION·FINDING·CORRECTION·ISSUE·OPEN·PROPOSITION·SUGGESTION·INFO·QUESTION
Severity: (blocking)/(high)/(med)/(low) — Priority: P0/P1/P2/P3/Parked

The dedup is a strictly-AFTER pass in stage_5_merge_tracks.run() (config STAGE5_DEDUP_ENABLED,
default False). The merge/orphan/Hungarian assignment is untouched, so the OFF path is byte-identical.

Acceptance (spec §3 C1/C2 + determinism):
  C1 (BLOCKING)  dedup OFF ⇒ stage_5 output byte-identical (SHA256) to the pre-fix run_test1_base
                 stage_5_tracks_merged.parquet.
  C2 (ON)        dedup ON ⇒ 0 duplicated (frame_id, src_det_idx); the audit's 1,995 removed; the
                 tie-break breakdown (rule1/rule2/rule3) is reported and every dup key is resolved.
  DET            dedup ON is deterministic: two ON runs produce byte-identical parquet.

C3 (the real no-regression gate: re-run 6→9 ON vs OFF, frags/player + NONE false-merge) is a
separate harness (scripts/s_stage5_dedup_c3.py) — it is not part of this smoke.

Run:  .venv/Scripts/python.exe scripts/s_stage5_dedup_smoke.py
"""
from __future__ import annotations

import hashlib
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

import src.exp_det_track.stage_5_merge_tracks as s5
from src.exp_det_track.utils import get_checkpoint_dir

BASE = _REPO / "data" / "experiments" / "stage2b_arms_2026-06-28" / "run_test1_base" / "pipeline"
PRE_FIX_S5 = BASE / "stage_5_tracks_merged.parquet"   # pre-fix output (the C1 SHA reference)

OFF_EXP = "s1fix_dedup_off"
ON_EXP = "s1fix_dedup_on"
ON2_EXP = "s1fix_dedup_on2"

results: list[tuple[bool, str]] = []


def check(cond: bool, desc: str) -> bool:
    print(f"  [{'PASS' if cond else 'FAIL'}] {desc}")
    results.append((cond, desc))
    return cond


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _seed(exp_id: str) -> Path:
    """Copy stage_3 + stage_4 (the stage-5 inputs) into a clean scratch exp dir; return its pipeline dir."""
    d = get_checkpoint_dir(exp_id)
    for name in ("stage_3_tracks_forward.parquet", "stage_4_tracks_backward.parquet"):
        shutil.copy2(BASE / name, d / name)
    stale = d / "stage_5_tracks_merged.parquet"
    if stale.exists():
        stale.unlink()
    return d


def _n_dupes(p: Path) -> tuple[int, int, int]:
    """(redundant_assignments, n_dup_keys, max_tids_on_a_key) over box_source=='original' rows."""
    df = pd.read_parquet(p)
    df = df[df.box_source == "original"] if "box_source" in df else df
    g = df.groupby(["frame_id", "src_det_idx"]).track_id.nunique()
    return int(len(df) - g.shape[0]), int((g >= 2).sum()), int(g.max())


def main() -> None:
    print("\n=== S1-FIX Stage-5 dedup smoke ===\n")
    if not PRE_FIX_S5.exists():
        print(f"[FAIL] pre-fix reference missing: {PRE_FIX_S5}")
        sys.exit(1)

    ref_sha = _sha(PRE_FIX_S5)
    ref_redundant, ref_dupkeys, ref_max = _n_dupes(PRE_FIX_S5)
    print(f"pre-fix reference: {ref_redundant} redundant assignments, {ref_dupkeys} dup keys, "
          f"max {ref_max} track_ids/key\n")

    # -- C1: dedup OFF is byte-identical to the pre-fix output ---------------------------------------
    print("C1 — dedup OFF byte-identity")
    off_dir = _seed(OFF_EXP)
    s5.run(exp_id=OFF_EXP, force_rerun=True, dedup_enabled=False)
    off_p = off_dir / "stage_5_tracks_merged.parquet"
    check(_sha(off_p) == ref_sha, f"dedup OFF SHA256 == pre-fix reference ({ref_sha[:12]}…)")
    print()

    # -- C2: dedup ON removes all duplicates --------------------------------------------------------
    print("C2 — dedup ON zero duplicates")
    on_dir = _seed(ON_EXP)
    s5.run(exp_id=ON_EXP, force_rerun=True, dedup_enabled=True)
    on_p = on_dir / "stage_5_tracks_merged.parquet"
    on_redundant, on_dupkeys, on_max = _n_dupes(on_p)
    check(on_dupkeys == 0, f"dedup ON ⇒ 0 duplicated (frame_id, src_det_idx) keys (got {on_dupkeys})")
    check(on_redundant == 0, f"dedup ON ⇒ 0 redundant assignments (got {on_redundant})")
    check(ref_dupkeys == 1995,
          f"pre-fix reference has the audited 1,995 dup keys (got {ref_dupkeys})")

    # explicit tie-break breakdown from the fix itself (re-run the pass in-process to read stats)
    fwd = pd.read_parquet(BASE / "stage_3_tracks_forward.parquet")
    pre = pd.read_parquet(off_p)               # the pre-fix (byte-identical) assembled output
    pre = pre[pre.box_source == "original"] if "box_source" in pre else pre
    deduped, stats = s5._dedup_assignments(pre, fwd)
    print("\n  tie-break breakdown:")
    print(f"    duplicate keys resolved : {stats['n_dup_keys']}")
    print(f"    rule1 (forward-owner)   : {stats['n_rule1_fwd_owner']}")
    print(f"    rule2 (higher-conf)     : {stats['n_rule2_higher_conf']}")
    print(f"    rule3 (smaller-id)      : {stats['n_rule3_smaller_id']}")
    print(f"    rows dropped            : {stats['n_dropped_rows']}")
    print(f"    tracks that lost frames : {stats['n_tracks_lost_frames']}")
    print(f"    tracks dropped to zero  : {stats['dropped_tracks']}")
    print("    top-5 concentrated pairs:")
    for (ta, tb), c in stats["top_pairs"][:5]:
        print(f"      ({ta}, {tb}): {c} dup keys")
    resolved = stats["n_rule1_fwd_owner"] + stats["n_rule2_higher_conf"] + stats["n_rule3_smaller_id"]
    check(resolved == stats["n_dup_keys"] == ref_dupkeys,
          f"every dup key resolved by exactly one rule ({resolved} == {ref_dupkeys})")

    # The correctness invariant: dedup removes only DUPLICATE (frame,det) rows, so the set of
    # unique physical detections is preserved exactly — nothing physical is lost.
    pre_keys = set(map(tuple, pre[["frame_id", "src_det_idx"]].values.tolist()))
    dd_keys = set(map(tuple, deduped[["frame_id", "src_det_idx"]].values.tolist()))
    check(pre_keys == dd_keys,
          f"unique (frame_id, src_det_idx) set preserved ({len(pre_keys)} keys, no detection lost)")
    # Guarded (expected) case: an orphan whose ENTIRE span is duplicate detections (100%-contained in
    # a forward track) reduces to zero unique frames and is dropped — spec §1 warns + drops. These add
    # zero coverage (every detection lives on under the forward id), so this is pure benefit, not loss.
    print(f"  [INFO] {len(stats['dropped_tracks'])} fully-redundant orphan(s) dropped "
          f"(all frames duplicate): {stats['dropped_tracks']} — expected per spec §1 guard")
    print()

    # -- DET: dedup ON is deterministic -------------------------------------------------------------
    print("DET — dedup ON determinism")
    on2_dir = _seed(ON2_EXP)
    s5.run(exp_id=ON2_EXP, force_rerun=True, dedup_enabled=True)
    on2_p = on2_dir / "stage_5_tracks_merged.parquet"
    check(_sha(on_p) == _sha(on2_p), "two dedup-ON runs produce byte-identical parquet")
    print()

    n_pass = sum(1 for ok, _ in results if ok)
    n_fail = sum(1 for ok, _ in results if not ok)
    print("=" * 55)
    print(f"Smoke complete: {n_pass} PASSED | {n_fail} FAILED")
    if n_fail:
        for ok, desc in results:
            if not ok:
                print(f"  [FAIL] {desc}")
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()

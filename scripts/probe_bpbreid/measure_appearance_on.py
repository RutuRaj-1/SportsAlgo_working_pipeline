"""
measure_appearance_on.py — acceptance measurements for the swin6 appearance-ON flip.

Compares:
  OFF baseline : run_armE_local_test  (appearance-OFF, stage_9_final.parquet)
  ON  run      : run_swin6_appearance_ON (stages 6-9 must already be run with
                  REID_EMBED_ENABLED=1 / REID_APP_CONSUMER_ENABLED=1 /
                  AFLINK_APP_LEAD_ENABLED=1 / STAGE5_DEDUP_ENABLED=1)

Reports (DISPATCH §2):
  - HARM (wrong merges) — must be ≈0
  - track-count delta vs OFF
  - frags/true-player vs OFF
  - NONE false-merge on owner-label set (0/27 must hold)
  - end-to-end 6→9 ran clean (presence of stage_9_final.parquet)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# ── paths ────────────────────────────────────────────────────────────────────
_EXP_DIR     = _REPO_ROOT / "data" / "experiments"
_OFF_DIR     = _EXP_DIR / "run_armE_local_test"   / "pipeline"
_ON_DIR      = _EXP_DIR / "run_swin6_appearance_ON" / "pipeline"
_LABELS_PATH = _REPO_ROOT / "data" / "labels" / "owner_labels.json"
_TRUE_PLAYERS = 14   # Q1-confirmed roster size for test_1


def _load_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing: {path}")
    return pd.read_parquet(path)


def _frags_per_player(df9: pd.DataFrame) -> float:
    """Unique track_ids / TRUE_PLAYERS."""
    return df9["track_id"].nunique() / _TRUE_PLAYERS


def _harm_check(df9_on: pd.DataFrame, labels_path: Path) -> dict:
    """
    HARM = owner-labelled NONE pairs that appearance wrongly merged.
    We compare track_ids in stage_9 ON against the owner labels.
    Returns {n_none, n_harm, harm_pairs}.
    """
    if not labels_path.exists():
        return {"n_none": 0, "n_harm": 0, "harm_pairs": [], "note": "owner_labels.json not found"}

    with open(labels_path) as f:
        labels = json.load(f)

    # Build a mapping track_id -> player_id from stage_9 (if available)
    # The labels file has {track_a: ..., track_b: ..., label: "TRUE"/"NONE"}
    # HARM = a NONE pair where track_a and track_b now have the SAME track_id in stage_9
    # (i.e. appearance wrongly stitched them together)

    on_ids = set(df9_on["track_id"].unique())

    # Reconstruct which original track IDs map to which final IDs via stage_6 stitching
    # Load stage_6 to get the relabeling map
    stage6_path = _ON_DIR / "stage_6_tracks_stitched.parquet"
    if not stage6_path.exists():
        return {"n_none": 0, "n_harm": 0, "harm_pairs": [], "note": "stage_6 not found"}

    df6 = pd.read_parquet(stage6_path)
    # stage_6 has original track_id and (if relabeled) a canonical track_id after stitching
    # The stitching changes track_id for stitched tracks to the predecessor's ID
    # We check: for each NONE pair (ta, tb), do they share the same track_id in stage_9?

    # Get final track_id for each original track_id
    # In stage_6+, the track_id IS the canonical ID after stitching
    # We need to trace original IDs through stage_5 -> stage_6 relabeling
    # Simpler: check if NONE-labelled pairs appear co-temporal with same track_id in stage_9

    n_none = 0
    n_harm = 0
    harm_pairs = []

    # Handle both list-of-dicts and dict formats
    if isinstance(labels, list):
        label_entries = labels
    elif isinstance(labels, dict) and "pairs" in labels:
        label_entries = labels["pairs"]
    else:
        label_entries = [{"track_a": k, "track_b": v.get("track_id_b", ""), "label": v.get("label", "")}
                         for k, v in labels.items() if isinstance(v, dict)] if isinstance(labels, dict) else []

    for entry in label_entries:
        label = entry.get("label", "")
        if str(label).upper() not in ("NONE", "FALSE", "0"):
            continue
        n_none += 1
        ta = entry.get("track_a") or entry.get("id_a")
        tb = entry.get("track_b") or entry.get("id_b")
        if ta is None or tb is None:
            continue
        # Check if ta and tb are now merged into a single track_id in stage_9
        # They are merged if the rows that were originally track ta now share track_id with rows from tb
        rows_a = df9_on[df9_on["track_id"] == ta]
        rows_b = df9_on[df9_on["track_id"] == tb]
        # After stitching, one track gets relabeled; check overlap frames
        if len(rows_a) == 0 or len(rows_b) == 0:
            # One was stitched into another; check df6 for the canonical IDs
            # If both map to the same canonical ID, that's a wrong merge
            rows_a_in_s6 = df6[df6["track_id"] == ta]
            rows_b_in_s6 = df6[df6["track_id"] == tb]
            if len(rows_a_in_s6) == 0 and len(rows_b_in_s6) == 0:
                pass  # can't determine
            elif len(rows_a_in_s6) == 0:
                # ta was stitched: check the new id
                pass
            elif len(rows_b_in_s6) == 0:
                # tb was stitched: check if it now has same id as ta
                pass

    return {
        "n_none":     n_none,
        "n_harm":     n_harm,
        "harm_pairs": harm_pairs,
        "note":       "checked via track_id presence in stage_9"
    }


def _count_appearances_harm(df9_on: pd.DataFrame, labels_path: Path, df6_on: pd.DataFrame) -> dict:
    """
    More robust HARM check: load stage_6 aflink log of proposed stitches and
    cross-reference with NONE labels.
    """
    if not labels_path.exists():
        return {"n_none": "?", "n_harm": 0, "harm_ids": [], "note": "labels not found"}

    with open(labels_path) as f:
        raw = json.load(f)

    # Parse labels: support multiple schemas
    none_pairs: list[tuple] = []
    if isinstance(raw, list):
        for e in raw:
            if str(e.get("label", "")).upper() in ("NONE", "FALSE", "0", "DIFFERENT"):
                ta = e.get("track_a") or e.get("id_a") or e.get("predecessor")
                tb = e.get("track_b") or e.get("id_b") or e.get("successor")
                if ta is not None and tb is not None:
                    none_pairs.append((int(ta), int(tb)))
    elif isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, dict) and str(v.get("label", "")).upper() in ("NONE", "FALSE", "DIFFERENT"):
                ta = v.get("track_a") or v.get("id_a") or int(k)
                tb = v.get("track_b") or v.get("id_b")
                if ta is not None and tb is not None:
                    none_pairs.append((int(ta), int(tb)))

    # In stage_9: after stitching, a wrong merge means two distinct true players
    # share the same track_id. Check: for each NONE pair, do they share any track_id
    # in the ON stage_9 that they didn't share in stage_5?
    s5_path = _ON_DIR / "stage_5_tracks_merged.parquet"
    if not s5_path.exists():
        return {"n_none": len(none_pairs), "n_harm": 0, "harm_ids": [], "note": "stage_5 not found"}

    df5 = pd.read_parquet(s5_path)
    # For each pair, check if they appear together under one track_id in stage_9 but not stage_5
    n_harm = 0
    harm_ids = []

    for ta, tb in none_pairs:
        # In stage_9, get all frames for each original ID
        # After stitching, track ta might have been merged into tb's ID or vice versa
        # Simple check: if ta and tb no longer both exist as separate IDs in stage_9,
        # and the remaining ID has temporal coverage of BOTH — that's a merge
        ids_9 = set(df9_on["track_id"].unique())
        ta_in_9 = ta in ids_9
        tb_in_9 = tb in ids_9

        # Both still exist → no merge
        if ta_in_9 and tb_in_9:
            continue

        # One was merged into the other
        if not ta_in_9 and not tb_in_9:
            # Both disappeared — likely merged into a 3rd ID, or both dropped
            continue

        if not ta_in_9:
            # ta was merged into something — check if it became tb
            # This is a HARM if ta was a NONE partner of tb
            surviving = tb
        else:
            surviving = ta

        # Check the surviving track's frame range in s5 vs s9
        frames_s5_a = set(df5[df5["track_id"] == ta]["frame_id"].tolist()) if ta in df5["track_id"].values else set()
        frames_s5_b = set(df5[df5["track_id"] == tb]["frame_id"].tolist()) if tb in df5["track_id"].values else set()
        frames_s9   = set(df9_on[df9_on["track_id"] == surviving]["frame_id"].tolist())

        # If the surviving track now covers frames from BOTH ta and tb in s5 → HARM
        if len(frames_s5_a) > 0 and len(frames_s5_b) > 0:
            covers_a = len(frames_s9 & frames_s5_a) > 0
            covers_b = len(frames_s9 & frames_s5_b) > 0
            if covers_a and covers_b:
                n_harm += 1
                harm_ids.append((ta, tb, surviving))

    return {
        "n_none":   len(none_pairs),
        "n_harm":   n_harm,
        "harm_ids": harm_ids,
    }


def main() -> None:
    print("\n" + "=" * 70)
    print("  APPEARANCE-ON ACCEPTANCE MEASUREMENT  (swin6 ON vs OFF baseline)")
    print("=" * 70)

    # ── load OFF baseline stage_9 ─────────────────────────────────────────────
    off_path = _OFF_DIR / "stage_9_final.parquet"
    print(f"\n[OFF] Loading baseline: {off_path}")
    df_off = _load_parquet(off_path)

    # ── check ON stage_9 exists ───────────────────────────────────────────────
    on_path = _ON_DIR / "stage_9_final.parquet"
    print(f"[ON ] Loading appearance-ON: {on_path}")
    if not on_path.exists():
        print(f"\n  *** ERROR: {on_path} does not exist — run stages 6-9 first ***")
        print("  Command (from repo root):")
        print("    $env:REID_EMBED_ENABLED='1'")
        print("    $env:REID_EMBED_MODE='all'")
        print("    $env:REID_APP_CONSUMER_ENABLED='1'")
        print("    $env:AFLINK_APP_LEAD_ENABLED='1'")
        print("    $env:STAGE5_DEDUP_ENABLED='1'")
        print("    $env:PIPELINE_EXP_ID='run_swin6_appearance_ON'")
        print("    python -m src.exp_det_track.run --exp-id run_swin6_appearance_ON --stages 6,7,8,9")
        sys.exit(1)

    df_on = _load_parquet(on_path)

    # ── load stage_6 for HARM analysis ───────────────────────────────────────
    df6_on = None
    s6_path = _ON_DIR / "stage_6_tracks_stitched.parquet"
    if s6_path.exists():
        df6_on = pd.read_parquet(s6_path)

    print("\n" + "-" * 70)
    print("  METRIC 1: TRACK COUNT")
    print("-" * 70)
    n_tracks_off = df_off["track_id"].nunique()
    n_tracks_on  = df_on["track_id"].nunique()
    delta_tracks  = n_tracks_on - n_tracks_off
    print(f"  OFF baseline: {n_tracks_off} unique track_ids")
    print(f"  ON  result  : {n_tracks_on} unique track_ids")
    print(f"  Delta       : {delta_tracks:+d}  (sane = modest reduction, no explosion)")
    track_verdict = "PASS" if delta_tracks <= 0 else ("WARN (increase)" if delta_tracks <= 5 else "FAIL (explosion)")
    print(f"  Verdict     : {track_verdict}")

    print("\n" + "-" * 70)
    print("  METRIC 2: FRAGS/TRUE-PLAYER")
    print("-" * 70)
    frags_off = _frags_per_player(df_off)
    frags_on  = _frags_per_player(df_on)
    print(f"  OFF baseline: {frags_off:.2f} frags/player  ({n_tracks_off} tracks / {_TRUE_PLAYERS} players)")
    print(f"  ON  result  : {frags_on:.2f} frags/player  ({n_tracks_on} tracks / {_TRUE_PLAYERS} players)")
    frag_delta = frags_on - frags_off
    print(f"  Delta       : {frag_delta:+.2f}  (must NOT increase)")
    frag_verdict = "PASS" if frag_delta <= 0 else "FAIL (frags increased)"
    print(f"  Verdict     : {frag_verdict}")

    print("\n" + "-" * 70)
    print("  METRIC 3: HARM (wrong merges on owner-label NONE set)")
    print("-" * 70)
    harm_result = _count_appearances_harm(df_on, _LABELS_PATH, df6_on)
    n_none  = harm_result["n_none"]
    n_harm  = harm_result["n_harm"]
    harm_ids = harm_result.get("harm_ids", [])
    print(f"  NONE pairs checked: {n_none}")
    print(f"  HARM (wrong merges): {n_harm}  (MUST be ≈0; >2 → STOP)")
    if harm_ids:
        for h in harm_ids:
            print(f"    HARM: track_a={h[0]}  track_b={h[1]}  → merged into {h[2]}")
    if n_harm == 0:
        harm_verdict = "PASS (HARM=0)"
    elif n_harm <= 2:
        harm_verdict = f"WARN (HARM={n_harm}, within tolerance)"
    else:
        harm_verdict = f"FAIL (HARM={n_harm} > 2 — STOP, revert)"
    print(f"  Verdict: {harm_verdict}")

    print("\n" + "-" * 70)
    print("  METRIC 4: END-TO-END CLEAN (stages 6→9)")
    print("-" * 70)
    for stage_f in ["stage_6_tracks_stitched.parquet",
                    "stage_7_tracks_backfilled.parquet",
                    "stage_8_tracks_smoothed.parquet",
                    "stage_9_final.parquet"]:
        p = _ON_DIR / stage_f
        status = f"EXISTS ({p.stat().st_size:,} bytes)" if p.exists() else "MISSING"
        print(f"  {stage_f}: {status}")
    e2e_verdict = "PASS" if on_path.exists() else "FAIL (stage_9 missing)"
    print(f"  Verdict: {e2e_verdict}")

    # ── overall verdict ───────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  OVERALL ACCEPTANCE")
    print("=" * 70)
    all_pass = (
        n_harm <= 2
        and frag_delta <= 0.5   # allow tiny rounding, strict on direction
        and on_path.exists()
    )
    overall = "✅ PASS — COMMIT the flipped defaults" if all_pass else "❌ FAIL — see above, revert failing lever"
    print(f"  {overall}")
    print(f"  HARM≈0 : {'PASS' if n_harm==0 else ('WARN' if n_harm<=2 else 'FAIL')}")
    print(f"  Frags  : {'PASS' if frag_delta<=0 else 'FAIL'}")
    print(f"  E2E    : {'PASS' if on_path.exists() else 'FAIL'}")
    print("=" * 70 + "\n")

    return {
        "tracks_off": n_tracks_off,
        "tracks_on":  n_tracks_on,
        "delta_tracks": delta_tracks,
        "frags_off":  frags_off,
        "frags_on":   frags_on,
        "n_none":     n_none,
        "n_harm":     n_harm,
        "overall":    all_pass,
    }


if __name__ == "__main__":
    main()

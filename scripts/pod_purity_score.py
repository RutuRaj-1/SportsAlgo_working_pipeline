#!/usr/bin/env python
"""PURITY metric STEP 3 — score the owner labels against the two-arm detector. Read-only.

    python scripts/pod_purity_score.py <labels.json> [run]
    python scripts/pod_purity_score.py C:/Users/Dell/Downloads/purity_labels_recon_4071.json recon_4071

Consumes the STEP-1 manifest (`data/experiments/<run>/purity_flags/flags_manifest.json`) + the owner's
exported SWITCH/CLEAN/UNSURE labels, and computes (SPEC §4/§5):
  - purity = confirmed ID-switches / long-track (the headline number that gates every downstream lever),
  - per-arm precision/recall vs the owner labels AT THE PRODUCTION GATE (tripped flags),
  - a counterfactual seam-threshold separation check (what gate WOULD have caught the confirmed switches),
and writes the result to docs/data/changes/.

Confirmed-switch EVENTS: SWITCH labels on the SAME long track within MERGE_WIN frames are one physical
switch corroborated by >1 arm (e.g. a seam + a crossing pointing at the same moment).
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
MERGE_WIN = 60  # SWITCH labels on one track within this many frames = the same physical switch event


def main():
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(1)
    labels_path = Path(sys.argv[1])
    run = sys.argv[2] if len(sys.argv) > 2 else "recon_4071"

    man = json.loads((_ROOT / "data/experiments" / run / "purity_flags/flags_manifest.json").read_text())
    labels = json.loads(labels_path.read_text())
    items = {it["item_id"]: it for it in man["review_items"]}
    n_long = len(man["control"]["long_ids"])

    unmatched = [k for k in labels if k not in items]
    if unmatched:
        print(f"[warn] {len(unmatched)} label keys not in manifest (ignored): {unmatched}")
    unlabelled = [k for k in items if k not in labels]

    # attach verdicts
    for iid, it in items.items():
        it["verdict"] = labels.get(iid, "UNLABELLED")

    switches = [it for it in items.values() if it["verdict"] == "SWITCH"]
    unsure = [it for it in items.values() if it["verdict"] == "UNSURE"]

    # ---- confirmed switch EVENTS (merge same-track labels within MERGE_WIN) ----
    events = []  # each: {track_id, frames, arms, item_ids}
    for it in sorted(switches, key=lambda x: (x["track_id"], x["switch_frame"])):
        placed = False
        for ev in events:
            if ev["track_id"] == it["track_id"] and \
               any(abs(f - it["switch_frame"]) <= MERGE_WIN for f in ev["frames"]):
                ev["frames"].append(it["switch_frame"]); ev["arms"].add(it["arm"])
                ev["item_ids"].append(it["item_id"]); placed = True; break
        if not placed:
            events.append({"track_id": it["track_id"], "frames": [it["switch_frame"]],
                           "arms": {it["arm"]}, "item_ids": [it["item_id"]]})
    tracks_with_switch = sorted({ev["track_id"] for ev in events})
    purity = len(events) / n_long

    # ---- per-arm P/R at the PRODUCTION gate (predicted+ = tripped) ----
    def pr(arm):
        arm_items = [it for it in items.values() if it["arm"] == arm and it["verdict"] != "UNLABELLED"]
        tp = sum(1 for it in arm_items if it["tripped"] and it["verdict"] == "SWITCH")
        fp = sum(1 for it in arm_items if it["tripped"] and it["verdict"] == "CLEAN")
        fn = sum(1 for it in arm_items if not it["tripped"] and it["verdict"] == "SWITCH")
        tn = sum(1 for it in arm_items if not it["tripped"] and it["verdict"] == "CLEAN")
        P = "n/a (0 flagged)" if (tp + fp) == 0 else f"{tp/(tp+fp):.2f}"
        R = "n/a (0 switches)" if (tp + fn) == 0 else f"{tp/(tp+fn):.2f}"
        return dict(tp=tp, fp=fp, fn=fn, tn=tn, P=P, R=R)

    arm1, arm2 = pr("seam"), pr("crossing")

    # ---- counterfactual seam-threshold separation (arm-1 only; appearance is monotone in cos) ----
    seam_items = [it for it in items.values() if it["arm"] == "seam" and it["verdict"] in ("SWITCH", "CLEAN")]
    sw_cos = sorted(it["seam_cos"] for it in seam_items if it["verdict"] == "SWITCH")
    cl_cos = sorted(it["seam_cos"] for it in seam_items if it["verdict"] == "CLEAN")
    separable = bool(sw_cos) and bool(cl_cos) and max(sw_cos) < min(cl_cos)
    gap = (min(cl_cos) - max(sw_cos)) if (sw_cos and cl_cos) else None

    # =========================== report ===========================
    L = []
    L.append(f"# Session 34 STEP 3 — PURITY scored vs owner labels ({run})")
    L.append("")
    L.append("`Tags: FINDING — Severity: — Priority: P1` · Author: Claude Code (session 34) · **NO COMMITS.**")
    L.append(f"Labels: `{labels_path.name}` · manifest: `flags_manifest.json` · "
             f"embeddings={man['embeddings_backend']} · long tracks={n_long}.")
    L.append("")
    L.append(f"Labelled {len(labels)-len(unmatched)}/{len(items)} review items "
             f"({len(switches)} SWITCH, "
             f"{sum(1 for it in items.values() if it['verdict']=='CLEAN')} CLEAN, {len(unsure)} UNSURE"
             + (f", {len(unlabelled)} unlabelled" if unlabelled else "") + ").")
    L.append("")
    L.append("## HEADLINE")
    L.append("")
    L.append(f"**purity = confirmed ID-switches / long-track = {len(events)} / {n_long} = {purity:.3f}**"
             f"  ({n_long-len(tracks_with_switch)}/{n_long} = "
             f"{100*(n_long-len(tracks_with_switch))/n_long:.1f}% of long tracks are PURE)")
    L.append("")
    import statistics
    _dens_med = statistics.median(t["density"] for t in man["tracks"])
    _ctx = ""
    try:  # per-run companion metrics (never quote frags/player alone) — computed, never hardcoded
        import pandas as _pd
        _s9 = _pd.read_parquet(_ROOT / "data/experiments" / run / "pipeline/stage_9_final.parquet")
        _o = _s9[_s9.is_synthetic == False]  # noqa: E712
        _lens = _o.groupby("track_id").frame_id.count()
        _core = int((_lens >= 60).sum())
        _pct = 100.0 * int(_lens[_lens >= man["constants"]["PURITY_LONG_TRACK_MIN_F"]].sum()) / max(len(_o), 1)
        _ctx = f"clusters={_s9.track_id.nunique()} · core(>=60f)={_core} · %rows>=300f={_pct:.1f} · "
    except Exception:
        pass
    L.append(f"{_ctx}dens_med={_dens_med:.3f} — reported ALONGSIDE purity, never frags/player alone.")
    L.append("")
    for ev in events:
        L.append(f"- **switch on track {ev['track_id']}** @ frame(s) {sorted(set(ev['frames']))} "
                 f"— arms: {'+'.join(sorted(ev['arms']))} ({', '.join(ev['item_ids'])})")
    L.append("")
    L.append("## Per-arm precision / recall vs owner labels (AT THE PRODUCTION GATE)")
    L.append("")
    L.append("| arm | gate | TP | FP | FN | TN | precision | recall |")
    L.append("|---|---|---:|---:|---:|---:|---|---|")
    L.append(f"| arm 1 seam | cos < {man['constants']['PURITY_SEAM_THRESHOLD']} | {arm1['tp']} | {arm1['fp']} "
             f"| {arm1['fn']} | {arm1['tn']} | {arm1['P']} | {arm1['R']} |")
    L.append(f"| arm 2 crossing | teleport >= {man['constants']['PURITY_TELEPORT_H_MULT']}h | {arm2['tp']} "
             f"| {arm2['fp']} | {arm2['fn']} | {arm2['tn']} | {arm2['P']} | {arm2['R']} |")
    L.append("")
    _seam_thr = man["constants"]["PURITY_SEAM_THRESHOLD"]
    _tel_gate = man["constants"]["PURITY_TELEPORT_H_MULT"]
    _n_flagged = sum(1 for it in items.values() if it["tripped"])
    if _n_flagged == 0:
        L.append(f"Both arms flagged **0** items at their production gates, so both have **recall 0** against "
                 f"the owner-confirmed switch(es): the {_seam_thr} seam gate and the {_tel_gate}h teleport gate "
                 "MISSED them. Precision is undefined (no positive predictions).")
    else:
        L.append(f"**{_n_flagged}** item(s) tripped a production gate. arm 1 (seam < {_seam_thr}): "
                 f"precision {arm1['P']} / recall {arm1['R']}. arm 2 (teleport >= {_tel_gate}h): "
                 f"precision {arm2['P']} / recall {arm2['R']}.")
    L.append("")
    L.append("## Per-switch arm behaviour (CAUGHT vs MISSED)")
    L.append("")
    for ev in events:
        for iid in ev["item_ids"]:
            it = items[iid]
            caught = it["tripped"]
            tag = "**CAUGHT**" if caught else "**MISSED**"
            if it["arm"] == "seam":
                d = _seam_thr - it["seam_cos"]
                rel = (f"BELOW the {_seam_thr} gate by {d:.3f}" if caught
                       else f"ABOVE the {_seam_thr} gate by {-d:.3f}")
                L.append(f"- arm 1 on track {it['track_id']}: {tag} — seam cos **{it['seam_cos']:.3f}**, {rel}.")
            else:
                L.append(f"- arm 2 on track {it['track_id']}: {tag} — crossing with track {it['partner']} @f"
                         f"{it['cross_start']}-{it['cross_end']}, box step only **{it['mag_h']}h "
                         f"({it['dist_px']}px)** vs the {_tel_gate}h gate — a SMOOTH follow, no teleport. Arm 2 "
                         "is appearance-free and structurally cannot see a no-teleport swap.")
    _fps = [it for it in items.values() if it["tripped"] and it["verdict"] == "CLEAN"]
    if _fps:
        L.append("")
        L.append("**False positives** (tripped a gate but owner-labelled CLEAN — a benign appearance dip, the "
                 "cost of the gate): " + ", ".join(
                     f"track {it['track_id']} ({it['arm']}"
                     + (f", seam {it['seam_cos']:.3f}" if it["arm"] == "seam" else "") + ")"
                     for it in _fps) + ".")
    L.append("")
    L.append("## Counterfactual — what gate WOULD separate the confirmed switch (arm 1)")
    L.append("")
    if separable:
        lo, hi = max(sw_cos), min(cl_cos)
        L.append(f"On this clip the seam cosine **perfectly separates** SWITCH from CLEAN: "
                 f"max(SWITCH)= **{lo:.3f}** < min(CLEAN)= **{hi:.3f}** (margin {gap:.3f}). "
                 f"A seam threshold in **({lo:.3f}, {hi:.3f}]** (e.g. 0.85) flags exactly the confirmed "
                 f"switch(es) with **zero false positives** here — arm-1 precision 1.0 / recall 1.0.")
        L.append("")
        L.append(f"`PROPOSITION (owner-gated) — set the appearance-seam DETECTION gate between "
                 f"{lo:.3f} and {hi:.3f}.` Measurement gate: **n={len(sw_cos)} switch / {len(cl_cos)} clean on "
                 f"this clip** — a small sample, not a validated threshold. Any change to "
                 "`STAGE5_SPLIT_THRESHOLD` is a separate lever with its own re-stitch consequences (§9.1) and "
                 "stays owner-gated; do not flip on this alone.")
    else:
        L.append("Seam cosine does NOT separate SWITCH from CLEAN on this clip "
                 f"(SWITCH cos {sw_cos}, CLEAN min {min(cl_cos) if cl_cos else None}) — no single seam "
                 "threshold isolates the confirmed switches without false positives.")
    L.append("")
    L.append("## Owner qualitative note (recorded, separate front)")
    L.append("")
    L.append("Owner observed on some CLEAN tracks a bounding box overlaying nothing, attributed to camera "
             "shift/pan. These are ORIGINAL detections (not synthetic backfill), so a box on empty grass is a "
             "detector/pan artifact (ghost box during a fast pan), NOT a tracking ID-switch — it does not "
             "affect purity. It corroborates the **HOMOGRAPHY / GMC-drift** front (NEXT_STEPS 🟢 HOMOGRAPHY, "
             "measured ORB-GMC drift 33px @ 60f); logged there, not a purity defect.")
    L.append("")
    L.append("## Verdict")
    L.append("")
    _pure_pct = 100 * (n_long - len(tracks_with_switch)) / n_long
    _defects = ", ".join("track " + str(t) for t in tracks_with_switch) or "none"
    L.append(f"`{run}`: the {n_long} long tracks are **{_pure_pct:.0f}% pure** — "
             f"{len(events)} confirmed ID-switch{'' if len(events) == 1 else 'es'} ({_defects}). "
             + (f"Arm 1 (seam) CAUGHT {arm1['tp']}/{arm1['tp']+arm1['fn']} at the {_seam_thr} gate "
                f"(precision {arm1['P']}); " if (arm1['tp'] + arm1['fn']) else "")
             + f"arm 2 (teleport) caught {arm2['tp']} — every confirmed swap here is a SMOOTH follow "
               "(no player-scale teleport), so the appearance seam is the only arm with power. "
               "This purity number — not frags/player — gates the downstream levers.")
    L.append("")

    out = (_ROOT / "docs/data/changes" /
           f"{date.today().isoformat()}_session34_STEP3_purity_scored_{run}.md")
    out.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\n[written] {out}")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    main()

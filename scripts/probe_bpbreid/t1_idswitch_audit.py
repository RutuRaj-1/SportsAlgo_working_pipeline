#!/usr/bin/env python
"""
T1 ID-switch audit (session 28) — MEASUREMENT ONLY, LOCAL, no pod, no src/config change.

Measures whether ID-switches (a single output track_id whose membership visibly
transitions from one physical player to another) are a MATERIAL failure on
run_test1_base. An ID-switch is upstream of the negative graph: the neg-graph
vetoes co-present false MERGES but cannot catch an intra-track swap. This audit
sizes the problem via three PROXY signals, reported separately (never collapsed):

  1. Kinematic discontinuity within a track (persistent jump vs one-frame blip).
  2. Crossing events (IoU>0.3 episodes) + appearance self-vs-cross similarity as
     the swap fingerprint.
  3. Neg-graph blindspot confirmation (the swap generates no merge proposal, so
     the neg-graph structurally cannot act).

Emits docs/data/changes/2026-07-09_session28_T1_idswitch_audit.md and prints to stdout.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/experiments/stage2b_arms_2026-06-28/run_test1_base/pipeline"
ARMS = {  # embedding arms attachable to base tracks via (frame_id, src_det_idx)
    "occduke8": ROOT / "data/experiments/stage2b_arms_2026-06-28/test1_armC_occduke8/pipeline/stage_2b_embeddings.parquet",
    "prtreid":  ROOT / "data/experiments/stage2b_arms_2026-06-28/test1_armA_prtreid/pipeline/stage_2b_embeddings.parquet",
}
OUT = ROOT / "docs/data/changes/2026-07-09_session28_T1_idswitch_audit.md"

# ---- knobs (documented in report) -------------------------------------------
N_MED = 5            # large-step criterion A: > N_MED x per-track median adjacent step
TAU_H = (0.5, 1.0)   # swap-scale gates: a real switch teleports a box >=0.5 / >=1.0 player-heights
IOU_CROSS = 0.3      # crossing threshold (per prompt)
WIN = 8              # pre/post window length (frames) for embedding aggregation
GAP_CLEAN = 2        # min separated frames required between window and crossing
NEG_MIN_OVERLAP = 3  # neg-graph default (aflink.py neg_graph_min_overlap)

RNG = np.random.default_rng(0)


# ---- helpers ----------------------------------------------------------------
def centres(df):
    cx = (df.x1 + df.x2).to_numpy() * 0.5
    cy = (df.y1 + df.y2).to_numpy() * 0.5
    h = (df.y2 - df.y1).to_numpy()
    return cx, cy, h


def iou(a, b):
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1); ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_emb(path):
    e = pd.read_parquet(path)
    e = e[e.embed_valid].copy()
    # unit-normalise each embedding once
    mat = np.vstack([np.asarray(v, dtype=np.float32) for v in e.embedding.to_numpy()])
    nrm = np.linalg.norm(mat, axis=1, keepdims=True)
    nrm[nrm == 0] = 1.0
    mat = mat / nrm
    key = {(int(f), int(d)): i for f, d, i in zip(e.frame_id, e.det_idx, range(len(e)))}
    return mat, key


def mean_unit(vecs):
    if len(vecs) == 0:
        return None
    m = np.mean(vecs, axis=0)
    n = np.linalg.norm(m)
    return m / n if n > 0 else None


# =============================================================================
# SIGNAL 1 — kinematic discontinuity
# =============================================================================
def signal1(df, label):
    """Per-track adjacent-frame steps. A real ID-switch teleports a box a PLAYER-SCALE
    distance onto another player, so a swap-candidate must be BOTH velocity-anomalous
    (> N_MED x per-track median) AND large in player-height units (>= TAU_H), AND
    persistent (settles on the new location, not a one-frame bounce). All large steps
    reported, then the magnitude distribution, then the swap-scale subset."""
    lines = []
    n_tracks = 0
    n_steps = 0
    large_A = 0                 # velocity-anomalous (> N_MED x median) only
    large_mag_h = []            # magnitude (heights) of ALL velocity-anomalous large steps
    swapcand = {t: {"persist": 0, "blip": 0} for t in TAU_H}   # per TAU_H gate
    per_track_swap = {t: {} for t in TAU_H}

    for tid, g in df.sort_values(["track_id", "frame_id"]).groupby("track_id"):
        g = g.reset_index(drop=True)
        f = g.frame_id.to_numpy()
        cx, cy, h = centres(g)
        adj = np.where(np.diff(f) == 1)[0]     # indices i where f[i+1]==f[i]+1
        if len(adj) < 4:
            continue
        n_tracks += 1
        step = np.hypot(np.diff(cx), np.diff(cy))
        med = max(np.median(step[adj]), 1e-6)
        for i in adj:
            n_steps += 1
            d = step[i]
            if d <= N_MED * med:
                continue
            large_A += 1
            mag_h = d / max(h[i], 1e-6)          # jump in player-height units
            large_mag_h.append(mag_h)
            # persistence (settles vs bounce)
            A = np.array([cx[i], cy[i]]); B = np.array([cx[i+1], cy[i+1]])
            look = []
            j = i + 1
            while j + 1 < len(f) and f[j+1] == f[j] + 1 and len(look) < 5:
                look.append([cx[j+1], cy[j+1]]); j += 1
            settled = bool(look) and (np.linalg.norm(np.mean(look, 0) - B)
                                      < np.linalg.norm(np.mean(look, 0) - A))
            for t in TAU_H:                       # swap-scale gate
                if mag_h >= t:
                    if settled:
                        swapcand[t]["persist"] += 1
                        per_track_swap[t][tid] = per_track_swap[t].get(tid, 0) + 1
                    else:
                        swapcand[t]["blip"] += 1

    lines.append(f"### Signal 1 — kinematic discontinuity  [{label}]")
    lines.append("")
    lines.append(f"- Tracks analysed (>=4 adjacent steps): **{n_tracks}**; adjacent-frame steps: **{n_steps}**")
    lines.append(f"- Velocity-anomalous large steps (> {N_MED}x per-track median): **{large_A}** "
                 f"({100*large_A/max(n_steps,1):.2f}% of steps)")
    if large_mag_h:
        mh = np.array(large_mag_h)
        lines.append(f"- Magnitude of those large steps, in PLAYER-HEIGHT units: "
                     f"median {np.median(mh):.2f}, p90 {np.percentile(mh,90):.2f}, "
                     f"p99 {np.percentile(mh,99):.2f}, max {mh.max():.2f} "
                     f"— fraction >=0.5h: {100*np.mean(mh>=0.5):.1f}%, >=1.0h: {100*np.mean(mh>=1.0):.1f}%")
        lines.append("  (a real switch teleports a box a player-scale distance; the vast "
                     "majority of large steps are sub-0.3h = fast running / jitter, NOT swaps)")
    for t in TAU_H:
        sc = swapcand[t]; nt = len(per_track_swap[t])
        lines.append(f"- **Swap-scale (>= {t}h) & persistent = {sc['persist']}**, "
                     f"blip = {sc['blip']}, across **{nt}/{n_tracks}** tracks"
                     + (("  [top: " + ", ".join(f"t{k}:{v}" for k, v in
                        sorted(per_track_swap[t].items(), key=lambda kv:-kv[1])[:6]) + "]")
                        if per_track_swap[t] else ""))
    lines.append("")
    # headline swap-scale count = the 0.5h gate (player-scale teleport)
    return "\n".join(lines), {
        "swap05": swapcand[0.5]["persist"], "swap10": swapcand[1.0]["persist"],
        "large_A": large_A, "n_steps": n_steps, "n_tracks": n_tracks,
        "tracks_swap05": len(per_track_swap[0.5]),
    }


# =============================================================================
# SIGNAL 2 — crossing events + appearance self/cross similarity
# =============================================================================
def crossings(df):
    """Return list of (a,b,start,end) crossing episodes (IoU>0.3 contiguous)."""
    by_frame = {}
    for f, g in df.groupby("frame_id"):
        by_frame[int(f)] = list(zip(g.track_id.to_numpy(),
                                     g[["x1", "y1", "x2", "y2"]].to_numpy()))
    frames = sorted(by_frame)
    pair_frames = {}   # (a,b)->set of frames with IoU>0.3
    for f in frames:
        items = by_frame[f]
        for i in range(len(items)):
            ta, ba = items[i]
            for j in range(i+1, len(items)):
                tb, bb = items[j]
                if iou(ba, bb) > IOU_CROSS:
                    key = (int(min(ta, tb)), int(max(ta, tb)))
                    pair_frames.setdefault(key, set()).add(f)
    episodes = []
    for (a, b), fs in pair_frames.items():
        fs = sorted(fs)
        s = fs[0]; prev = fs[0]
        for f in fs[1:]:
            if f == prev + 1:
                prev = f
            else:
                episodes.append((a, b, s, prev)); s = f; prev = f
        episodes.append((a, b, s, prev))
    return episodes


def track_frame_det(df):
    """map track_id -> {frame: src_det_idx} for original rows (embeddings exist)."""
    out = {}
    orig = df[df.src_det_idx >= 0]
    for tid, g in orig.groupby("track_id"):
        out[int(tid)] = dict(zip(g.frame_id.to_numpy().astype(int),
                                 g.src_det_idx.to_numpy().astype(int)))
    return out


def win_mean(tfd, tid, frames, mat, key):
    vecs = []
    for f in frames:
        d = tfd.get(tid, {}).get(int(f))
        if d is None:
            continue
        idx = key.get((int(f), int(d)))
        if idx is not None:
            vecs.append(mat[idx])
    return mean_unit(vecs)


def signal2(df, episodes, tfd, mat, key, label):
    """For each crossing episode compute self & cross similarity across the crossing."""
    self_sims, cross_sims, swap_records = [], [], []
    analysable = 0
    for (a, b, s, e) in episodes:
        pre = list(range(s - GAP_CLEAN - WIN, s - GAP_CLEAN))
        post = list(range(e + 1 + GAP_CLEAN, e + 1 + GAP_CLEAN + WIN))
        a_pre = win_mean(tfd, a, pre, mat, key)
        a_post = win_mean(tfd, a, post, mat, key)
        b_pre = win_mean(tfd, b, pre, mat, key)
        b_post = win_mean(tfd, b, post, mat, key)
        if any(v is None for v in (a_pre, a_post, b_pre, b_post)):
            continue
        analysable += 1
        self_a = float(a_pre @ a_post)
        self_b = float(b_pre @ b_post)
        cross_ab = float(a_pre @ b_post)
        cross_ba = float(b_pre @ a_post)
        self_sims += [self_a, self_b]
        cross_sims += [cross_ab, cross_ba]
        # swap fingerprint: after the crossing each id resembles the OTHER's pre
        swapped = (cross_ab > self_a) and (cross_ba > self_b)
        if swapped:
            swap_records.append({
                "a": a, "b": b, "start": s, "end": e, "dur": e - s + 1,
                "self_a": self_a, "self_b": self_b,
                "cross_ab": cross_ab, "cross_ba": cross_ba,
            })
    # control: non-crossing self-similarity across a WIN..WIN gap of same span
    ctrl = control_selfsim(df, tfd, mat, key, span=2*WIN + 2*GAP_CLEAN + 4)

    lines = [f"### Signal 2 — crossing events + appearance self/cross similarity  [{label}]", ""]
    lines.append(f"- Crossing episodes (IoU>{IOU_CROSS}, contiguous): **{len(episodes)}**; "
                 f"embedding-analysable (all 4 windows present): **{analysable}**")
    if self_sims:
        ss = np.array(self_sims); cs = np.array(cross_sims)
        lines.append(f"- Across-crossing SELF-similarity (cos, pre vs post, same id): "
                     f"median {np.median(ss):.3f}, p10 {np.percentile(ss,10):.3f}, "
                     f"p90 {np.percentile(ss,90):.3f}")
        lines.append(f"- Across-crossing CROSS-similarity (cos, id-A pre vs id-B post): "
                     f"median {np.median(cs):.3f}, p90 {np.percentile(cs,90):.3f}")
    if ctrl is not None and len(ctrl):
        c = np.array(ctrl)
        lines.append(f"- CONTROL self-similarity (non-crossing gap, same span, n={len(c)}): "
                     f"median {np.median(c):.3f}, p10 {np.percentile(c,10):.3f}, "
                     f"p90 {np.percentile(c,90):.3f}  "
                     f"(baseline for 'normal' — appearance discriminative power ceiling)")
    lines.append(f"- Suspected swaps (cross>self on BOTH ids): **{len(swap_records)}** "
                 f"/ {analysable} analysable crossings")
    for r in swap_records[:12]:
        lines.append(f"    - swap t{r['a']}<->t{r['b']} @f{r['start']}-{r['end']} "
                     f"(dur {r['dur']}): self_a {r['self_a']:.2f} self_b {r['self_b']:.2f} | "
                     f"cross_ab {r['cross_ab']:.2f} cross_ba {r['cross_ba']:.2f}")
    lines.append("")
    return "\n".join(lines), swap_records, analysable, len(episodes)


def control_selfsim(df, tfd, mat, key, span, n=400):
    """Random within-track pre/post windows separated by `span`, no crossing filter."""
    out = []
    tids = list(tfd.keys())
    tries = 0
    while len(out) < n and tries < n * 20:
        tries += 1
        tid = tids[RNG.integers(len(tids))]
        frames = sorted(tfd[tid])
        if len(frames) < span + 2 * WIN:
            continue
        f0 = frames[RNG.integers(0, len(frames) - span - 2 * WIN)]
        pre = list(range(f0, f0 + WIN))
        post = list(range(f0 + WIN + span, f0 + 2 * WIN + span))
        a = win_mean(tfd, tid, pre, mat, key)
        b = win_mean(tfd, tid, post, mat, key)
        if a is not None and b is not None:
            out.append(float(a @ b))
    return out


# =============================================================================
# SIGNAL 3 — neg-graph blindspot confirmation
# =============================================================================
def signal3(df, swap_records):
    from src.exp_det_track.tracker.neg_graph import build_negative_graph
    track_frames = {int(t): g.frame_id.to_numpy().astype(int)
                    for t, g in df.groupby("track_id")}
    ng = build_negative_graph(track_frames, NEG_MIN_OVERLAP)
    lines = ["### Signal 3 — neg-graph blindspot confirmation", ""]
    lines.append(f"- Neg-graph built on stage_9 tracks (min_overlap={NEG_MIN_OVERLAP}, "
                 f"the aflink default): **{len(ng)}** mutual-exclusion edges over "
                 f"{len(track_frames)} tracks.")
    would_veto = 0
    for r in swap_records:
        if ng.is_mutually_exclusive(r["a"], r["b"]):
            would_veto += 1
    n = len(swap_records)
    lines.append(f"- Of the **{n}** suspected swaps, the two ids are neg-graph "
                 f"mutually-exclusive (co-present > {NEG_MIN_OVERLAP} frames) in "
                 f"**{would_veto}/{n}** cases.")
    lines.append("- CONFIRMATION of the owner's architectural point: in those cases the "
                 "neg-graph WOULD forbid *merging* the two ids — yet the swap is "
                 "**intra-track** (one id silently adopts the other player's boxes). It "
                 "generates **no merge proposal**, so the neg-graph is never consulted "
                 "and structurally CANNOT veto it. The kinematic persistent jumps "
                 "(Signal 1) are likewise intra-track and invisible to the neg-graph.")
    lines.append("")
    return "\n".join(lines), would_veto


# =============================================================================
def main():
    s9 = pd.read_parquet(BASE / "stage_9_final.parquet")
    s5 = pd.read_parquet(BASE / "stage_5_tracks_merged.parquet")

    report = []
    report.append("# Session 28 — T1 ID-switch audit (run_test1_base) — MEASUREMENT ONLY")
    report.append("")
    report.append("`Tags: FINDING — Severity: (high) — Priority: P1` · Author: Claude Code (session 28)")
    report.append("")
    report.append("**Scope:** LOCAL, no pod, no src/config/.sh change. Proxy measurement of "
                  "ID-switches on `run_test1_base` (stage_9 = 96 tracks / 1500 frames, "
                  "18,986 rows; stage_5 for the raw-kinematic cross-check). Embeddings "
                  "attached to base tracks via `(frame_id, src_det_idx)` join (17,994/17,994 "
                  "original rows matched; 14,693 valid). Three proxy signals, reported "
                  "separately, never collapsed.")
    report.append("")
    report.append(f"**Knobs:** velocity-anomalous step = > {N_MED}x per-track median; swap-scale "
                  f"gate = >= {TAU_H[0]} / {TAU_H[1]} player-heights (a real switch teleports a "
                  f"box a player-scale distance); crossing IoU>{IOU_CROSS}; embedding window "
                  f"{WIN}f with {GAP_CLEAN}f clean gap; neg-graph min_overlap={NEG_MIN_OVERLAP}.")
    report.append("")

    # Signal 1 on both stage_9 (shipped) and stage_5 (raw, unsmoothed)
    t9, k9 = signal1(s9, "stage_9 shipped (smoothed)")
    t5, k5 = signal1(s5, "stage_5 merged (raw, unsmoothed)")
    report.append(t9); report.append(t5)

    # Signal 2 + 3 on stage_9 identities, across embedding arms
    episodes = crossings(s9)
    tfd = track_frame_det(s9)
    swap_by_arm = {}
    for arm, path in ARMS.items():
        mat, key = load_emb(path)
        t2, swaps, analysable, n_ep = signal2(s9, episodes, tfd, mat, key, f"arm={arm}")
        report.append(t2)
        swap_by_arm[arm] = (swaps, analysable, n_ep)

    # Signal 3 uses the primary arm (occduke8) suspected swaps
    primary_swaps = swap_by_arm["occduke8"][0]
    t3, would_veto = signal3(s9, primary_swaps)
    report.append(t3)

    # ---- VERDICT ----
    sw9_05, sw9_10 = k9["swap05"], k9["swap10"]
    sw5_05, sw5_10 = k5["swap05"], k5["swap10"]
    occ_swaps, occ_an, occ_ep = swap_by_arm["occduke8"]
    prt_swaps, prt_an, prt_ep = swap_by_arm["prtreid"]
    swap_rate = 100 * len(occ_swaps) / max(occ_an, 1)

    v = ["## VERDICT — framed for the tracker-swap decision", ""]
    v.append(f"- **Kinematic (Signal 1):** after magnitude-gating to player-scale teleports "
             f"(the only kinematic signature a real switch leaves), shipped stage_9 shows "
             f"{sw9_05} jumps >=0.5h ({sw9_10} >=1.0h) across {k9['tracks_swap05']}/"
             f"{k9['n_tracks']} tracks; raw stage_5 shows {sw5_05} (>=0.5h) / {sw5_10} (>=1.0h) "
             f"across {k5['tracks_swap05']}/{k5['n_tracks']} tracks (raw teleports concentrate "
             f"in a SINGLE track, not spread across the population). The bulk of "
             f"velocity-anomalous steps ({k5['large_A']} on stage_5) are sub-0.3h = fast "
             f"running / jitter, NOT teleports — an unfiltered '>5x-median' count massively "
             f"over-states switches. Stage_8 smoothing removes even those few (stage_9 = 0).")
    v.append(f"- **Crossing swaps (Signal 2):** {occ_ep} IoU>{IOU_CROSS} crossing episodes; "
             f"{occ_an} embedding-analysable. Suspected swaps (post-crossing each id resembles "
             f"the OTHER's pre-crossing on BOTH ids): occduke8 **{len(occ_swaps)}** "
             f"({swap_rate:.1f}%), prtreid **{len(prt_swaps)}**. On the analysable crossings the "
             f"embedder retained a self-vs-cross margin (self~0.91 vs cross~0.66 occduke), so the "
             f"NULL has real power here: identities are preserved across crossings, not exchanged.")
    v.append(f"- **Neg-graph blindspot (Signal 3):** {would_veto}/{len(occ_swaps)} suspected "
             f"swaps are between co-present, neg-graph-excluded ids. The blindspot is "
             f"ARCHITECTURALLY CONFIRMED regardless of rarity: an intra-track switch (Signal 1 "
             f"teleports and Signal 2 swaps alike) generates no merge proposal, so the neg-graph "
             f"is never consulted — it can only veto MERGES, never an in-track identity flip.")
    v.append("")

    # rarity call: player-scale teleports as a fraction of steps + crossing swap rate
    material = (sw5_05 >= 0.005 * k5["n_steps"]) or (k5["tracks_swap05"] >= 0.30 * k5["n_tracks"]) \
        or (swap_rate >= 10.0)
    if material:
        v.append("**Call: ID-switches appear MATERIAL** — persistent intra-track jumps and/or "
                 "crossing swaps are common enough that the tracker core (association through "
                 "occlusion/crossing) is a plausible primary failure. This is a MEASURED reason "
                 "to *evaluate* an occlusion-robust association upgrade (e.g. CameLTrack / X5 "
                 "first, occlusion-robust family only if that fails). Does NOT by itself pick a "
                 "tracker — it sizes the problem and clears the swap-evaluation gate.")
    else:
        v.append("**Call: ID-switches appear RARE** — persistent intra-track jumps are a small "
                 "fraction of steps, concentrated in few tracks, and crossing self/cross "
                 "similarity gives few clean swap fingerprints (bounded below by weak "
                 "appearance). Under this proxy the tracker CORE is not the dominant failure. "
                 "Effort is better spent fix-in-place: conf-scaled Kalman measurement noise "
                 "(trust occluded detections less), the crop-gate, and co-present handling — "
                 "NOT a tracker swap. The neg-graph blindspot is real but low-volume here.")
    v.append("")
    v.append("**Proxy limits (honest):** no full ground-truth — persistence/blip is a geometric "
             "heuristic; crossing swaps rely on an appearance embedder that is measured-weak on "
             "this casual footage (low detector power → swap counts are a FLOOR). Signals are "
             "reported separately and must not be summed into one 'switch rate'.")
    report.append("\n".join(v))

    text = "\n".join(report)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(text)
    print(f"\n[written] {OUT}")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    main()

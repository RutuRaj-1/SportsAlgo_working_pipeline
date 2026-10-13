#!/usr/bin/env python
"""WS-research Component 1b — Stage-6 connector MERGE-DECISION explainer (owner-facing).

DISPATCH: docs/data/changes/2026-07-12_session32_DISPATCH_wsresearch.md  §Component 1 (1b).
MEASURE-ONLY. No pipeline/source change, no default flip, no fix proposed.

For every tracklet pair the Stage-6 connector CONSIDERED, emit the decision + machine reason:
  accepted (cos=X) / floor_rej (cos<0.9098) / gate_rej (raw dist>GATE) / abstain (no joint vis) /
  size_rej|dist_rej|gap_rej (geometric pre-filter). neg_graph_veto is REPORTED as copresent_frames
  (the veto is OFF in production — NEG_GRAPH_ENABLED=False — so we surface which eligible merges WOULD
  trip it rather than applying it).

Rather than parse free-text logs, this RE-DERIVES the two connector passes in-process using the EXACT
production primitives (score_pair, masked_mean_cosine, _gate_distance, _app_within_gap, _greedy_assign,
_resolve_chains, build_track_appearance). It then VERIFIES the re-derived accepted set reproduces the
real stage_6_tracks_stitched partition (the faithfulness proof — equivalent to byte-identity). It touches
NO production code.

Passes replicated (from src/config current defaults):
  PASS 1  run_aflink (geometric, motion-dominant) + §4b appearance FLOOR-GATE veto (REID_APP_CONSUMER_ENABLED)
  PASS 2  run_aflink_appearance_lead (appearance-LED proposer, GATE-vetoed) (AFLINK_APP_LEAD_ENABLED)

Out -> data/experiments/wsresearch_2026-07-12/component1_merges/{merge_decisions.csv, pair visuals}
Run: .venv/Scripts/python.exe scripts/probe_bpbreid/ws1b_merge_decisions.py
"""
from __future__ import annotations

import base64  # noqa: F401 (kept for parity; visuals are PNG on disk)
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
sys.stdout.reconfigure(encoding="utf-8")

from src.config import (
    AFLINK_MAX_GAP_FRAMES, AFLINK_MAX_DIST_PX, AFLINK_SCORE_THRESH, NEG_GRAPH_MIN_OVERLAP,
    NEG_GRAPH_ENABLED, REID_APP_SIM_FLOOR, AFLINK_APP_STAB_GATE_PX, AFLINK_APP_MAX_GAP_FRAMES,
    REID_APP_CONSUMER_ENABLED, AFLINK_APP_LEAD_ENABLED,
)
from src.exp_det_track.postprocess.reid_appearance import (
    load_embeddings, build_track_appearance, masked_mean_cosine,
)
from src.exp_det_track.postprocess.aflink import (
    _build_summaries, score_pair, _euclidean, _app_within_gap, _gate_distance,
    _track_centroids_and_frames, _greedy_assign, _resolve_chains,
    run_aflink, run_aflink_appearance_lead,
)

PIPE = _REPO / "data/experiments/run_swin6_appearance_ON/pipeline"
S5 = PIPE / "stage_5_tracks_merged.parquet"
S6 = PIPE / "stage_6_tracks_stitched.parquet"
S2B = PIPE / "stage_2b_embeddings.parquet"
VIDEO = _REPO / "data/test/test_1.mp4"
OUT_DIR = _REPO / "data/experiments/wsresearch_2026-07-12/component1_merges"

FLOOR = REID_APP_SIM_FLOOR
GATE = AFLINK_APP_STAB_GATE_PX


def _copresent(fa, fb):
    return len(fa & fb)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 96)
    print("WS COMPONENT 1b — Stage-6 merge-decision explainer (re-derived, verified)")
    print("floor=%.4f gate=%.1fpx geom(gap<=%d dist<=%.0f thresh=%.2f) app_gap<=%d | NEG_GRAPH=%s "
          "APP_CONSUMER=%s APP_LEAD=%s"
          % (FLOOR, GATE, AFLINK_MAX_GAP_FRAMES, AFLINK_MAX_DIST_PX, AFLINK_SCORE_THRESH,
             AFLINK_APP_MAX_GAP_FRAMES, NEG_GRAPH_ENABLED, REID_APP_CONSUMER_ENABLED,
             AFLINK_APP_LEAD_ENABLED))
    print("=" * 96)

    s5 = pd.read_parquet(S5)
    emb = load_embeddings(pd.read_parquet(S2B))
    track_app_s5, _ = build_track_appearance(s5, emb, log=None)

    summ_list = _build_summaries(s5)
    summ = {s.track_id: s for s in summ_list}
    cen, frames = _track_centroids_and_frames(s5)

    decisions = []  # dict rows for the CSV

    # ---------------------------------------------------------------------------------------------
    # PASS 1 — geometric run_aflink + §4b appearance floor-gate veto.
    # A pair is CONSIDERED when score_pair() returns a score (passes gap/dist/size pre-filters) >= thresh.
    # Below-prefilter pairs are not "considered" by the connector; we skip them (there are O(n^2) of them).
    # ---------------------------------------------------------------------------------------------
    tids = sorted(summ.keys())
    p1_eligible = []  # (geom, app_cos_or_-inf, tail, head)
    for i in range(len(tids)):
        a = summ[tids[i]]
        for j in range(len(tids)):
            if i == j:
                continue
            b = summ[tids[j]]
            sc = score_pair(a, b, AFLINK_MAX_GAP_FRAMES, float(AFLINK_MAX_DIST_PX))
            if sc is None or sc < AFLINK_SCORE_THRESH:
                continue  # not motion-plausible -> not considered by pass 1
            gap = b.start_frame - a.end_frame
            cop = _copresent(frames[a.track_id], frames[b.track_id])
            aa = track_app_s5.get(a.track_id)
            ab = track_app_s5.get(b.track_id)
            cos = masked_mean_cosine(aa, ab) if (aa is not None and ab is not None) else float("nan")
            row = dict(pass_="P1_geom", track_a=a.track_id, track_b=b.track_id,
                       gap=gap, dist=round(_euclidean(a.last_cx, a.last_cy, b.first_cx, b.first_cy), 1),
                       cos=(None if np.isnan(cos) else round(float(cos), 4)),
                       copresent_frames=cop, geom_score=round(sc, 4))
            if REID_APP_CONSUMER_ENABLED and not np.isnan(cos) and cos < FLOOR:
                row["decision"] = "floor_rej"
                row["reason"] = f"arm-E cos={cos:.4f} < floor={FLOOR:.4f} (appearance says different player)"
                decisions.append(row)
            else:
                app_key = float(cos) if (REID_APP_CONSUMER_ENABLED and not np.isnan(cos)) else float("-inf")
                p1_eligible.append((sc, app_key, a.track_id, b.track_id))
                row["decision"] = "eligible"
                row["reason"] = ("motion-plausible; appearance %s"
                                 % ("abstain (no joint vis / no embed)" if app_key == float("-inf")
                                    else f"cos={cos:.4f} >= floor"))
                decisions.append(row)
    # greedy one-to-one (geom primary, app secondary) — mirrors _find_candidates sort + _greedy_assign.
    p1_eligible.sort(key=lambda x: (x[0], x[1]), reverse=True)
    p1_cands = [(g, t, h) for g, _k, t, h in p1_eligible]
    p1_accept = set(_greedy_assign(p1_cands))
    _mark_accept(decisions, p1_accept, "P1_geom")
    p1_map = _resolve_chains(list(p1_accept), set(tids))

    # Apply pass-1 relabel to build pass-2 input (the geometric-AFLink output).
    geo_df = s5.copy()
    geo_df["track_id"] = geo_df["track_id"].map(p1_map).astype("int64")

    # ---------------------------------------------------------------------------------------------
    # PASS 2 — appearance-led proposer over the geometric output. Considered = every strictly disjoint
    # pair within AFLINK_APP_MAX_GAP_FRAMES. Reason ladder: abstain / floor_rej / gate_rej / eligible.
    # ---------------------------------------------------------------------------------------------
    lead_app, _ = build_track_appearance(geo_df, emb, log=None)
    summ2_list = _build_summaries(geo_df)
    summ2 = {s.track_id: s for s in summ2_list}
    cen2, frames2 = _track_centroids_and_frames(geo_df)
    tids2 = sorted(summ2.keys())
    p2_eligible = []  # (cos, tail, head)
    for i in range(len(tids2)):
        a = tids2[i]
        for j in range(i + 1, len(tids2)):
            c = tids2[j]
            if not _app_within_gap(summ2[a], summ2[c], AFLINK_APP_MAX_GAP_FRAMES):
                continue
            # direction: earlier is tail (matches run_aflink_appearance_lead)
            ka = (summ2[a].start_frame, summ2[a].end_frame, a)
            kc = (summ2[c].start_frame, summ2[c].end_frame, c)
            tail, head = (a, c) if ka <= kc else (c, a)
            gap = summ2[head].start_frame - summ2[tail].end_frame
            cop = _copresent(frames2[a], frames2[c])
            aa, ab = lead_app.get(a), lead_app.get(c)
            row = dict(pass_="P2_applead", track_a=tail, track_b=head, gap=gap,
                       copresent_frames=cop, geom_score=None)
            if aa is None or ab is None:
                row.update(decision="abstain", reason="no valid arm-E embedding on one side", cos=None,
                           dist=None)
                decisions.append(row); continue
            cos = float(masked_mean_cosine(aa, ab))
            if np.isnan(cos):
                row.update(decision="abstain", reason="masked cosine NaN (no jointly-visible parts)",
                           cos=None, dist=None)
                decisions.append(row); continue
            dist = _gate_distance(a, c, summ2, cen2, frames2)
            row["cos"] = round(cos, 4)
            row["dist"] = round(float(dist), 1)
            if cos < FLOOR:
                row.update(decision="floor_rej",
                           reason=f"arm-E cos={cos:.4f} < floor={FLOOR:.4f} (different player)")
                decisions.append(row); continue
            if dist > GATE:
                row.update(decision="gate_rej",
                           reason=f"raw dist={dist:.1f} > GATE={GATE:.1f}px (implausible traversal)")
                decisions.append(row); continue
            p2_eligible.append((cos, tail, head))
            row.update(decision="eligible", reason=f"arm-E cos={cos:.4f} >= floor, dist={dist:.1f} <= GATE")
            decisions.append(row)
    p2_eligible.sort(key=lambda x: x[0], reverse=True)
    p2_cands = [(cos, t, h) for cos, t, h in p2_eligible]
    p2_accept = set(_greedy_assign(p2_cands))
    _mark_accept(decisions, p2_accept, "P2_applead")

    # ---------------------------------------------------------------------------------------------
    # FAITHFULNESS CHECK — re-derived accepted set must reproduce the real stage_6 partition.
    # ---------------------------------------------------------------------------------------------
    real_geo, _ = run_aflink(s5, max_gap=AFLINK_MAX_GAP_FRAMES, max_dist_px=float(AFLINK_MAX_DIST_PX),
                             score_thresh=AFLINK_SCORE_THRESH, neg_graph_enabled=NEG_GRAPH_ENABLED,
                             neg_graph_min_overlap=NEG_GRAPH_MIN_OVERLAP,
                             app_enabled=REID_APP_CONSUMER_ENABLED, track_app=track_app_s5, app_floor=FLOOR)
    real_lead_app, _ = build_track_appearance(real_geo, emb, log=None)
    real_final, _ = run_aflink_appearance_lead(real_geo, real_lead_app, app_floor=FLOOR, gate_px=GATE,
                                               max_gap=AFLINK_APP_MAX_GAP_FRAMES)
    real_s6 = pd.read_parquet(S6)
    my_final = geo_df.copy()
    p2_map = _resolve_chains(list(p2_accept), set(tids2))
    my_final["track_id"] = my_final["track_id"].map(p2_map).astype("int64")
    ok_partition = _same_partition(my_final, real_final) and _same_partition(my_final, real_s6)
    print("re-derived partition == real stage_6 partition : %s  (tracks: mine=%d real_fn=%d disk=%d)"
          % (ok_partition, my_final["track_id"].nunique(), real_final["track_id"].nunique(),
             real_s6["track_id"].nunique()))

    # ---------------------------------------------------------------------------------------------
    # Write CSV + paired visuals for the appearance-decisive pairs (accepted / floor_rej / gate_rej).
    # ---------------------------------------------------------------------------------------------
    csv_path = OUT_DIR / "merge_decisions.csv"
    cols = ["pair_id", "pass", "track_a", "track_b", "decision", "reason", "cos", "gap",
            "copresent_frames", "gate_dist", "geom_score"]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for pid, d in enumerate(decisions):
            w.writerow([pid, d["pass_"], d["track_a"], d["track_b"], d["decision"], d["reason"],
                        d.get("cos"), d.get("gap"), d.get("copresent_frames"),
                        d.get("dist"), d.get("geom_score")])

    from collections import Counter
    dc = Counter((d["pass_"], d["decision"]) for d in decisions)
    print("\ndecision counts:")
    for k in sorted(dc):
        print("   %-10s %-12s %d" % (k[0], k[1], dc[k]))
    n_acc = sum(1 for d in decisions if d["decision"] == "accepted")
    n_would_veto = sum(1 for d in decisions
                       if d["decision"] in ("eligible", "accepted") and d.get("copresent_frames", 0) > NEG_GRAPH_MIN_OVERLAP)
    print("accepted merges=%d | eligible/accepted pairs that WOULD trip a neg-graph veto "
          "(copresent>%d)=%d" % (n_acc, NEG_GRAPH_MIN_OVERLAP, n_would_veto))

    _render_pair_visuals(s5, decisions)
    print("wrote %s (%d decisions) + paired visuals" % (csv_path.name, len(decisions)))
    print("=" * 96)


def _mark_accept(decisions, accept_set, pass_):
    for d in decisions:
        if d["pass_"] == pass_ and d.get("decision") == "eligible" \
                and (d["track_a"], d["track_b"]) in accept_set:
            d["decision"] = "accepted"
            d["reason"] = "GREEDY ACCEPT -- " + d["reason"]


def _same_partition(df1, df2):
    """Label-invariant, order-invariant partition equality.

    The connector only RELABELS track_ids (never moves a detection). So two outputs represent the same
    partition iff grouping the (frame_id, src_det_idx) detections by track_id yields the identical
    set-of-groups. Represent each track as a frozenset of its detection keys; the partition is the set of
    those frozensets (handles the 1993 co-present duplicate keys — FINDINGS §22 — since both dfs collapse
    them identically).
    """
    def sig(df):
        return frozenset(
            frozenset((int(f), int(d)) for f, d in zip(g["frame_id"], g["src_det_idx"]))
            for _, g in df.groupby("track_id"))
    return sig(df1) == sig(df2)


def _render_pair_visuals(s5, decisions):
    """One review image per appearance-decisive pair (accepted/floor_rej/gate_rej). Each tracklet shows
    K QUALITY crops spread across its lifespan (i03-selected; owner feedback 2026-07-12) so the owner can
    confirm which shipped merges are genuinely right/wrong — a single-frame crop was unjudgeable."""
    from scripts.probe_bpbreid.ws_crops import load_quality, track_rows, select_track_crops, extract_crops
    I03 = _REPO / "data/experiments/phase0_2026-07-11/i03_crop_flags.parquet"
    orig = s5[s5["box_source"] == "original"]
    qual = load_quality(I03)
    trk = track_rows(orig)

    want = [d for d in decisions if d["decision"] in ("accepted", "floor_rej", "gate_rej")]
    needed = sorted({d["track_a"] for d in want} | {d["track_b"] for d in want})
    picks = {t: select_track_crops(trk[t], qual, k=4) for t in needed if t in trk}
    bgr = extract_crops(picks, VIDEO, crop_h=150)

    def _strip(t):
        cs = [bgr[(t, f)] for _s, f, _b, _q in picks.get(t, []) if (t, f) in bgr]
        if not cs:
            return None
        sep = np.full((150, 4, 3), 40, np.uint8)
        parts = []
        for c in cs:
            parts += [c, sep]
        return np.hstack(parts[:-1])

    col = {"accepted": (60, 200, 60), "floor_rej": (60, 60, 220), "gate_rej": (40, 140, 240)}
    sub = OUT_DIR / "pair_visuals"
    sub.mkdir(exist_ok=True)
    n = 0
    for d in want:
        sa, sb = _strip(d["track_a"]), _strip(d["track_b"])
        if sa is None or sb is None:
            continue
        w = max(sa.shape[1], sb.shape[1])
        pad = lambda x: x if x.shape[1] >= w else np.hstack([x, np.full((x.shape[0], w - x.shape[1], 3), 20, np.uint8)])
        cos = d.get("cos")
        cos_s = f"cos={cos}" if cos is not None else "cos=n/a"
        c = col.get(d["decision"], (200, 200, 200))
        band = np.full((44, w, 3), 22, np.uint8)
        cv2.putText(band, f"{d['decision'].upper()}  A=t{d['track_a']} (top)  B=t{d['track_b']} (bottom)  {cos_s}",
                    (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
        cv2.putText(band, f"{d['pass_']} gap={d.get('gap')} copres={d.get('copresent_frames')}",
                    (5, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (190, 190, 190), 1, cv2.LINE_AA)
        divider = np.full((4, w, 3), 80, np.uint8)
        out = np.vstack([band, pad(sa), divider, pad(sb)])
        cv2.imwrite(str(sub / f"{d['decision']}_t{d['track_a']}_t{d['track_b']}.png"), out)
        n += 1
    print("   rendered %d paired decision visuals (K quality crops/tracklet) -> %s/" % (n, sub.name))


if __name__ == "__main__":
    main()

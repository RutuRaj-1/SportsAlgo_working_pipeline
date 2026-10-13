#!/usr/bin/env python
"""Phase-0 I0-1 — Gap ceiling & stab-gate instrumentation for the G1 appearance-led proposer.

DISPATCH: docs/data/changes/2026-07-11_session30_DISPATCH_phase0_investigation.md  §I0-1
Substrate: data/experiments/run_swin6_appearance_ON/pipeline (stages 1-5 frozen from run_armE_local_test,
           swin6 embeddings; K=6 parts, D=512). Video: data/test/test_1.mp4. Affines: probe_stabilized.

MEASUREMENT ONLY — no config change, no default flip, no pipeline stage touched. Reproduces the EXACT
production Stage-6 appearance-led pass (run_aflink -> build_track_appearance -> run_aflink_appearance_lead
inputs) by importing the shipped functions, then instruments the pair enumeration to capture the pairs the
gap CEILING (AFLINK_APP_MAX_GAP_FRAMES) excludes as candidates.

Reports:
  (a) count of ceiling-excluded strictly-disjoint pairs with masked cosine >= REID_APP_SIM_FLOOR
      = genuine appearance matches lost to the 60-frame ceiling;
  (b) histogram of their gap_frames (how far would we need to reach?);
  (c) raw-px vs GMC(affine)-compensated endpoint displacement for those pairs
      (tests the crop-window-teleport hypothesis: big raw / small GMC => pixel gate is the wrong space);
  + the stab-gate margin distribution for the pairs that DID enter (gap<=ceiling): how close to binding.

Run: .venv/Scripts/python.exe scripts/probe_bpbreid/phase0_i01_gap_gate.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
sys.stdout.reconfigure(encoding="utf-8")

from src.config import (
    AFLINK_MAX_GAP_FRAMES, AFLINK_MAX_DIST_PX, AFLINK_SCORE_THRESH,
    NEG_GRAPH_ENABLED, NEG_GRAPH_MIN_OVERLAP,
    REID_APP_CONSUMER_ENABLED, JERSEY_MODE, REID_APP_SIM_FLOOR,
    AFLINK_APP_STAB_GATE_PX, AFLINK_APP_MAX_GAP_FRAMES,
)
from src.exp_det_track.postprocess.aflink import (
    run_aflink, _build_summaries, _track_centroids_and_frames, _gate_distance,
)
from src.exp_det_track.postprocess.reid_appearance import (
    build_track_appearance, load_embeddings, masked_mean_cosine,
)

PIPE   = _REPO / "data/experiments/run_swin6_appearance_ON/pipeline"
S5     = PIPE / "stage_5_tracks_merged.parquet"
S2B    = PIPE / "stage_2b_embeddings.parquet"
AFFINE = _REPO / "scripts/probe_stabilized/affines.parquet"
OUT_DIR = _REPO / "data/experiments/phase0_2026-07-11"
FLOOR   = REID_APP_SIM_FLOOR


# ── GMC / affine coordinate substrate (same construction as stabilize_eval.load_affines) ──
def load_affines():
    df = pd.read_parquet(AFFINE).sort_values("frame_id").reset_index(drop=True)
    n = int(df.frame_id.max()) + 1
    W = np.repeat(np.eye(3, dtype=np.float64)[None], n, axis=0)
    for r in df.itertuples(index=False):
        W[int(r.frame_id)] = np.array([[r.a11, r.a12, r.tx],
                                       [r.a21, r.a22, r.ty],
                                       [0, 0, 1.0]])
    C = np.repeat(np.eye(3, dtype=np.float64)[None], n, axis=0)  # C_t maps frame t -> frame 0
    for t in range(1, n):
        C[t] = C[t - 1] @ W[t]
    return C


def _apply(M, x, y):
    p = M @ np.array([x, y, 1.0])
    return float(p[0]), float(p[1])


def _gmc_endpoint_distance(a, c, summ, C):
    """GMC-compensated endpoint displacement between two strictly-disjoint tracklets.

    Map the earlier tracklet's last centroid and the later tracklet's first centroid both into frame-0
    coords via the cumulative affine, then Euclidean. Removes camera pan between the two endpoints so a
    stationary player whose crop-window merely swept across the static panorama reads as ~0."""
    sa, sc = summ[a], summ[c]
    if sc.start_frame >= sa.end_frame:            # a earlier: a.last(f=end_a) -> c.first(f=start_c)
        ue, ve = _apply(C[sa.end_frame],   sa.last_cx,  sa.last_cy)
        ul, vl = _apply(C[sc.start_frame], sc.first_cx, sc.first_cy)
    elif sa.start_frame >= sc.end_frame:          # c earlier
        ue, ve = _apply(C[sc.end_frame],   sc.last_cx,  sc.last_cy)
        ul, vl = _apply(C[sa.start_frame], sa.first_cx, sa.first_cy)
    else:                                          # interleaved (should not happen for disjoint) fallback
        ue, ve = _apply(C[sa.end_frame],   sa.last_cx,  sa.last_cy)
        ul, vl = _apply(C[sc.start_frame], sc.first_cx, sc.first_cy)
    return float(np.hypot(ue - ul, ve - vl))


def _disjoint_gap(sa, sc):
    """Positive frame gap for a strictly-disjoint pair, else None (co-present / overlapping)."""
    if sa.end_frame < sc.start_frame:
        return sc.start_frame - sa.end_frame
    if sc.end_frame < sa.start_frame:
        return sa.start_frame - sc.end_frame
    return None


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 96)
    print("PHASE-0 I0-1 — gap ceiling & stab gate (G1 appearance-led proposer)")
    print("substrate: run_swin6_appearance_ON | floor=%.4f | ceiling(AFLINK_APP_MAX_GAP)=%d | GATE=%.1fpx"
          % (FLOOR, AFLINK_APP_MAX_GAP_FRAMES, AFLINK_APP_STAB_GATE_PX))
    print("=" * 96)

    in_df = pd.read_parquet(S5)
    emb_df = pd.read_parquet(S2B)
    emb_by_key = load_embeddings(emb_df)
    C = load_affines()

    # --- Reproduce production Stage-6 exactly up to the appearance-lead input (out_df + descriptors) ---
    _app_enabled = REID_APP_CONSUMER_ENABLED and not JERSEY_MODE
    v1_track_app, _ = build_track_appearance(in_df, emb_by_key, log=None)
    out_df, _ = run_aflink(
        df=in_df, max_gap=AFLINK_MAX_GAP_FRAMES, max_dist_px=float(AFLINK_MAX_DIST_PX),
        score_thresh=AFLINK_SCORE_THRESH, neg_graph_enabled=NEG_GRAPH_ENABLED,
        neg_graph_min_overlap=NEG_GRAPH_MIN_OVERLAP, app_enabled=_app_enabled,
        track_app=v1_track_app, app_floor=FLOOR,
    )
    # Proposer descriptors are rebuilt from the POST-geometric-relabel out_df (production line).
    track_app, _ = build_track_appearance(out_df, emb_by_key, log=None)
    summaries = _build_summaries(out_df)
    summ = {s.track_id: s for s in summaries}
    cen, frames = _track_centroids_and_frames(out_df)
    tids = sorted(summ.keys())
    print("geometric-AFLink out_df: %d tracks (proposer input); tracks_with_app=%d"
          % (len(tids), len(track_app)))

    # --- Enumerate EVERY unordered strictly-disjoint pair; classify entered vs ceiling-excluded ---
    rows = []
    for i in range(len(tids)):
        a = tids[i]
        for j in range(i + 1, len(tids)):
            c = tids[j]
            gap = _disjoint_gap(summ[a], summ[c])
            if gap is None or gap <= 0:
                continue  # co-present / overlapping: out of the strict-after connector scope entirely
            aa = track_app.get(a); ab = track_app.get(c)
            if aa is None or ab is None:
                cos = float("nan"); abstain = True
            else:
                cos = float(masked_mean_cosine(aa, ab)); abstain = bool(np.isnan(cos))
            raw_disp = _gate_distance(a, c, summ, cen, frames)      # raw-pixel endpoint distance (shipped)
            gmc_disp = _gmc_endpoint_distance(a, c, summ, C)        # affine-compensated endpoint distance
            rows.append(dict(
                tail=a if summ[a].end_frame <= summ[c].end_frame else c,
                head=c if summ[a].end_frame <= summ[c].end_frame else a,
                track_a=a, track_c=c, gap_frames=int(gap),
                cosine=(None if abstain else round(cos, 4)),
                abstain=abstain,
                entered=bool(gap <= AFLINK_APP_MAX_GAP_FRAMES),
                raw_px_disp=round(raw_disp, 2),
                gmc_disp=round(gmc_disp, 2),
                above_floor=(False if abstain else bool(cos >= FLOOR)),
                within_gate=bool(raw_disp <= AFLINK_APP_STAB_GATE_PX),
            ))
    df = pd.DataFrame(rows)
    df.to_parquet(OUT_DIR / "i01_disjoint_pairs.parquet", index=False)
    print("\nenumerated %d strictly-disjoint pairs (gap>0). entered(gap<=%d)=%d  ceiling-excluded(gap>%d)=%d"
          % (len(df), AFLINK_APP_MAX_GAP_FRAMES, int(df.entered.sum()),
             AFLINK_APP_MAX_GAP_FRAMES, int((~df.entered).sum())))

    # ── (a) genuine matches lost to the ceiling ────────────────────────────────────────────────
    excl = df[~df.entered]
    excl_scored = excl[~excl.abstain]
    lost = excl[excl.above_floor]
    print("\n--- (a) CEILING-EXCLUDED pairs (gap>%d) ---" % AFLINK_APP_MAX_GAP_FRAMES)
    print("  total ceiling-excluded            : %d" % len(excl))
    print("  ... with a scored (non-abstain) cos: %d" % len(excl_scored))
    print("  ... cos >= floor(%.4f)  [GENUINE MATCHES LOST TO CEILING]: %d" % (FLOOR, len(lost)))
    print("  ... of those ALSO within GATE(%.0fpx): %d  (would stitch if ceiling were lifted)"
          % (AFLINK_APP_STAB_GATE_PX, int(lost.within_gate.sum())))

    # ── (b) gap histogram of the lost pairs ────────────────────────────────────────────────────
    print("\n--- (b) gap_frames histogram of the %d genuine matches lost to the ceiling ---" % len(lost))
    if len(lost):
        bins = [60, 90, 120, 180, 240, 360, 600, 10**9]
        labels = ["61-90", "91-120", "121-180", "181-240", "241-360", "361-600", "600+"]
        gh = pd.cut(lost.gap_frames, bins=bins, labels=labels, right=True)
        for lab, cnt in gh.value_counts().reindex(labels).items():
            print("  gap %-8s : %d" % (lab, int(cnt if not np.isnan(cnt) else 0)))
        print("  gap stats: min=%d p50=%d p90=%d max=%d"
              % (lost.gap_frames.min(), int(lost.gap_frames.median()),
                 int(lost.gap_frames.quantile(0.9)), lost.gap_frames.max()))

    # ── (c) raw vs GMC displacement for the lost pairs (crop-window-teleport test) ─────────────
    print("\n--- (c) raw-px vs GMC-compensated endpoint displacement (lost pairs) ---")
    if len(lost):
        r = lost.raw_px_disp; g = lost.gmc_disp
        print("  raw-px disp : min=%.0f p50=%.0f p90=%.0f max=%.0f" %
              (r.min(), r.median(), r.quantile(0.9), r.max()))
        print("  GMC   disp : min=%.0f p50=%.0f p90=%.0f max=%.0f" %
              (g.min(), g.median(), g.quantile(0.9), g.max()))
        ratio = (lost.raw_px_disp / lost.gmc_disp.clip(lower=1.0))
        print("  raw/GMC ratio (>1 => raw inflated by camera pan): p50=%.2f p90=%.2f max=%.2f"
              % (ratio.median(), ratio.quantile(0.9), ratio.max()))
        n_teleport = int(((lost.raw_px_disp > AFLINK_APP_STAB_GATE_PX) &
                          (lost.gmc_disp <= AFLINK_APP_STAB_GATE_PX)).sum())
        print("  pairs raw>GATE BUT GMC<=GATE (pure crop-window teleport): %d" % n_teleport)

    # ── stab-gate margin distribution for pairs that DID enter (gap<=ceiling, scored) ──────────
    ent = df[df.entered & ~df.abstain]
    ent_floor = ent[ent.above_floor]
    print("\n--- stab-gate margin for ENTERED scored pairs (n=%d; above-floor=%d) ---"
          % (len(ent), len(ent_floor)))
    if len(ent_floor):
        margin = AFLINK_APP_STAB_GATE_PX - ent_floor.raw_px_disp
        print("  entered above-floor raw_px_disp: min=%.0f p50=%.0f p90=%.0f max=%.0f (GATE=%.0f)"
              % (ent_floor.raw_px_disp.min(), ent_floor.raw_px_disp.median(),
                 ent_floor.raw_px_disp.quantile(0.9), ent_floor.raw_px_disp.max(),
                 AFLINK_APP_STAB_GATE_PX))
        print("  gate margin (GATE-dist): p50=%.0f p10=%.0f min=%.0f  => gate_rej among entered above-floor=%d"
              % (margin.median(), margin.quantile(0.1), margin.min(),
                 int((ent_floor.raw_px_disp > AFLINK_APP_STAB_GATE_PX).sum())))

    summary = {
        "substrate": "run_swin6_appearance_ON",
        "floor": FLOOR, "ceiling_frames": AFLINK_APP_MAX_GAP_FRAMES, "gate_px": AFLINK_APP_STAB_GATE_PX,
        "n_disjoint_pairs": int(len(df)),
        "n_entered": int(df.entered.sum()), "n_ceiling_excluded": int((~df.entered).sum()),
        "ceiling_excluded_scored": int(len(excl_scored)),
        "genuine_matches_lost_to_ceiling": int(len(lost)),
        "lost_also_within_gate": int(lost.within_gate.sum()) if len(lost) else 0,
        "lost_gap_min": int(lost.gap_frames.min()) if len(lost) else None,
        "lost_gap_p50": int(lost.gap_frames.median()) if len(lost) else None,
        "lost_gap_max": int(lost.gap_frames.max()) if len(lost) else None,
        "lost_raw_disp_p50": float(lost.raw_px_disp.median()) if len(lost) else None,
        "lost_gmc_disp_p50": float(lost.gmc_disp.median()) if len(lost) else None,
        "lost_crop_window_teleport": (int(((lost.raw_px_disp > AFLINK_APP_STAB_GATE_PX) &
                                           (lost.gmc_disp <= AFLINK_APP_STAB_GATE_PX)).sum())
                                      if len(lost) else 0),
        "entered_scored": int(len(ent)), "entered_above_floor": int(len(ent_floor)),
        "entered_above_floor_gate_rej": (int((ent_floor.raw_px_disp > AFLINK_APP_STAB_GATE_PX).sum())
                                         if len(ent_floor) else 0),
    }
    (OUT_DIR / "i01_summary.json").write_text(json.dumps(summary, indent=2))
    # top lost pairs for the report / owner eyeball
    if len(lost):
        lost.sort_values("cosine", ascending=False).head(15).to_csv(
            OUT_DIR / "i01_top_lost_pairs.csv", index=False)
    print("\n[i01] wrote %s , i01_summary.json , i01_top_lost_pairs.csv" % (OUT_DIR / "i01_disjoint_pairs.parquet"))
    print("=" * 96)


if __name__ == "__main__":
    main()

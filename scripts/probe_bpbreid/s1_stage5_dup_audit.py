#!/usr/bin/env python
"""S1 — Stage-5 duplicate-merge AUDIT (read-only, MEASUREMENT ONLY).

X4 found +1,995 duplicate detection-assignments in Stage-5 output. Code read confirmed the mechanism:
Stage-5 (`stage_5_merge_tracks.py`) uses a 1:1 Hungarian (`linear_sum_assignment`) that accepts AT MOST
ONE backward track per forward track. A co-present SECOND backward track overlapping the same forward
track is orphaned into the 200001+ namespace CARRYING the same underlying detections -> duplicate
`(frame_id, src_det_idx)` assignment.

This script ROOT-CAUSEs and SIZEs the defect. It does NOT fix it. It touches no producer file — it
reconstructs the Stage-5 assignment from stage_3/stage_4 (faithful reimplementation of the algorithm)
purely to attribute each duplicate.

Substrate (LOCAL): run_test1_base stage_3 / stage_4 / stage_5. box_source=="original" rows.
Reuses h2_orphan_audit conventions (ORPHAN_ID_START, IoU, overlap-ratio, eligible_unmatched bucketing).

Outputs a JSON blob to stdout + writes the summary CSVs beside the report.
No src/config/.sh touched. Safe during the crop-gate pod verify.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

_REPO = Path(__file__).resolve().parents[2]

# --- thresholds: verbatim from src.config / stage_5_merge_tracks.py -----------------------------------
ORPHAN_ID_START = 200_001            # stage_5_merge_tracks.py:36
MERGE_IOU_THRESH = 0.25              # config.py MERGE_IOU_THRESH
MERGE_MIN_OVERLAP_RATIO = 0.3       # config.py MERGE_MIN_OVERLAP_RATIO

BASE = _REPO / "data/experiments/stage2b_arms_2026-06-28/run_test1_base/pipeline"
S3 = BASE / "stage_3_tracks_forward.parquet"
S4 = BASE / "stage_4_tracks_backward.parquet"
S5 = BASE / "stage_5_tracks_merged.parquet"

A2_COPRESENT = _REPO / "data/experiments/audit_2026-07-06/a2_copresent_list.csv"

OUT_DIR = _REPO / "data/experiments/audit_2026-07-07_s1"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# --- geometry (matches h2_orphan_audit / stage_5) -----------------------------------------------------
def _iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1]); x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter == 0.0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def _mean_iou_overlap(fl, bl):
    """mean IoU over shared frames + temporal overlap ratio (n_shared / max_len). Matches stage_5."""
    common = set(fl) & set(bl)
    if not common:
        return 0.0, 0, 0.0
    n = len(common)
    mean_iou = float(np.mean([_iou(fl[f], bl[f]) for f in common]))
    overlap_ratio = n / max(len(fl), len(bl))
    return mean_iou, n, overlap_ratio


def _lookup(df):
    out = {}
    for r in df.itertuples(index=False):
        out.setdefault(int(r.track_id), {})[int(r.frame_id)] = np.array([r.x1, r.y1, r.x2, r.y2], np.float32)
    return out


# --- faithful re-run of the Stage-5 assignment (from stage_3/stage_4) --------------------------------
def reconstruct_assignment(fwd_df, bwd_df):
    fwd_lookup = _lookup(fwd_df)
    bwd_lookup = _lookup(bwd_df)
    fwd_ids = sorted(fwd_lookup.keys())
    bwd_ids = sorted(bwd_lookup.keys())

    n_f, n_b = len(fwd_ids), len(bwd_ids)
    cost = np.ones((n_f, n_b), dtype=np.float64)
    iou = np.zeros((n_f, n_b), dtype=np.float64)
    ovr = np.zeros((n_f, n_b), dtype=np.float64)
    for i, fid in enumerate(fwd_ids):
        for j, bid in enumerate(bwd_ids):
            mi, _, orr = _mean_iou_overlap(fwd_lookup[fid], bwd_lookup[bid])
            ovr[i, j] = orr
            if orr < MERGE_MIN_OVERLAP_RATIO:
                continue                       # impossible match — cost stays 1.0
            iou[i, j] = mi
            cost[i, j] = 1.0 - mi

    row_ind, col_ind = linear_sum_assignment(cost)
    accepted = []                              # (fwd_id, bwd_id)
    for r, c in zip(row_ind, col_ind):
        if iou[r, c] >= MERGE_IOU_THRESH:
            accepted.append((fwd_ids[r], bwd_ids[c]))
    matched_fwd = {p[0] for p in accepted}
    matched_bwd = {p[1] for p in accepted}

    # orphan reassignment — verbatim order: sorted unmatched bwd ids -> 200001, 200002, ...
    orphan_to_bwd = {}
    nxt = ORPHAN_ID_START
    for bid in bwd_ids:                         # groupby(track_id) yields sorted keys
        if bid in matched_bwd:
            continue
        orphan_to_bwd[nxt] = bid
        nxt += 1

    return dict(
        fwd_lookup=fwd_lookup, bwd_lookup=bwd_lookup,
        fwd_ids=fwd_ids, bwd_ids=bwd_ids,
        iou=iou, ovr=ovr, cost=cost,
        accepted=accepted, matched_fwd=matched_fwd, matched_bwd=matched_bwd,
        fwd_match_of={f: b for f, b in accepted},
        orphan_to_bwd=orphan_to_bwd,
    )


def classify_ns(tid):
    return "orphan" if tid >= ORPHAN_ID_START else "fwd"


def main():
    for p in (S3, S4, S5):
        if not p.exists():
            print(f"MISSING: {p}", file=sys.stderr); sys.exit(2)

    fwd_df = pd.read_parquet(S3)
    bwd_df = pd.read_parquet(S4)
    s5 = pd.read_parquet(S5)
    s5 = s5[s5.box_source == "original"] if "box_source" in s5 else s5

    R = {}

    # ============ STEP 1 — confirm the count ============
    grp = s5.groupby(["frame_id", "src_det_idx"]).track_id
    key_ntids = grp.nunique()
    dup_keys = key_ntids[key_ntids >= 2]
    n_rows = len(s5)
    n_unique = grp.ngroups
    R["step1_confirm"] = dict(
        total_original_rows=int(n_rows),
        unique_frame_det=int(n_unique),
        redundant_assignments=int(n_rows - n_unique),
        n_dup_keys=int(len(dup_keys)),
        max_tids_on_a_key=int(key_ntids.max()),
        keys_with_3plus=int((key_ntids >= 3).sum()),
    )

    # per-duplicate-key track_id sets
    dupset = dup_keys.index
    keyed = s5.set_index(["frame_id", "src_det_idx"])
    dup_track_sets = {}
    for k in dupset:
        tids = sorted(set(int(t) for t in np.atleast_1d(keyed.loc[k, "track_id"].values)))
        dup_track_sets[k] = tids

    # ============ STEP 2 — classify each duplicate ============
    cls_counter = defaultdict(int)
    for k, tids in dup_track_sets.items():
        ns = tuple(sorted(classify_ns(t) for t in tids))
        cls_counter[ns] += 1
    R["step2_classify"] = {" x ".join(k): v for k, v in sorted(cls_counter.items())}

    # ============ STEP 3 — distinct track-pairs ============
    pair_dupcount = defaultdict(int)
    for k, tids in dup_track_sets.items():
        # enumerate unordered pairs among the tids on this key
        for i in range(len(tids)):
            for j in range(i + 1, len(tids)):
                pair_dupcount[(tids[i], tids[j])] += 1
    pairs_sorted = sorted(pair_dupcount.items(), key=lambda kv: -kv[1])
    R["step3_pairs"] = dict(
        n_distinct_pairs=len(pair_dupcount),
        top20=[{"pair": list(p), "ns": [classify_ns(p[0]), classify_ns(p[1])], "dup_keys": c}
               for p, c in pairs_sorted[:20]],
        dupcount_distribution=dict(
            zip(*[x.tolist() for x in np.unique(list(pair_dupcount.values()), return_counts=True)])
        ),
    )

    # ============ reconstruct assignment for mergeability ============
    A = reconstruct_assignment(fwd_df, bwd_df)

    # sanity: reconstructed orphan set vs stage_5 orphan set
    recon_orphans = set(A["orphan_to_bwd"].keys())
    s5_orphans = set(int(t) for t in s5.track_id.unique() if t >= ORPHAN_ID_START)
    R["recon_sanity"] = dict(
        recon_accepted_pairs=len(A["accepted"]),
        recon_orphan_ids=len(recon_orphans),
        s5_orphan_ids=len(s5_orphans),
        orphan_sets_match=bool(recon_orphans == s5_orphans),
    )

    # ============ STEP 4 — mergeability distribution for (fwd, orphan) duplicate pairs ============
    fwd_orphan_pairs = [(a, b) for (a, b) in pair_dupcount
                        if {classify_ns(a), classify_ns(b)} == {"fwd", "orphan"}]
    step4_rows = []
    smoking_gun = 0
    for (a, b) in fwd_orphan_pairs:
        fwd_id = a if classify_ns(a) == "fwd" else b
        orph_id = b if classify_ns(a) == "fwd" else a
        bwd_id = A["orphan_to_bwd"].get(orph_id)
        if bwd_id is None or fwd_id not in A["fwd_lookup"]:
            mi, ov = float("nan"), float("nan"); f_claimed_by = None; mergeable = None
        else:
            mi, _, ov = _mean_iou_overlap(A["fwd_lookup"][fwd_id], A["bwd_lookup"][bwd_id])
            f_claimed_by = A["fwd_match_of"].get(fwd_id)  # the bwd id the fwd actually merged with (or None)
            mergeable = bool(ov >= MERGE_MIN_OVERLAP_RATIO and mi >= MERGE_IOU_THRESH)
            if mergeable and f_claimed_by is not None:
                smoking_gun += 1
        step4_rows.append(dict(
            fwd_id=int(fwd_id), orphan_id=int(orph_id), bwd_id=(int(bwd_id) if bwd_id is not None else None),
            mean_iou=(None if mi != mi else round(mi, 4)),
            overlap_ratio=(None if ov != ov else round(ov, 4)),
            dup_keys=pair_dupcount[(a, b)],
            fwd_already_matched_to_bwd=(int(f_claimed_by) if f_claimed_by is not None else None),
            mergeable_if_available=mergeable,
        ))

    ious = [r["mean_iou"] for r in step4_rows if r["mean_iou"] is not None]
    ovs = [r["overlap_ratio"] for r in step4_rows if r["overlap_ratio"] is not None]

    def _dist(a):
        if not a:
            return {}
        a = np.array(a)
        return dict(n=len(a), min=round(float(a.min()), 4), p25=round(float(np.percentile(a, 25)), 4),
                    med=round(float(np.median(a)), 4), p75=round(float(np.percentile(a, 75)), 4),
                    max=round(float(a.max()), 4), mean=round(float(a.mean()), 4))

    R["step4_mergeability"] = dict(
        n_fwd_orphan_pairs=len(fwd_orphan_pairs),
        mean_iou_dist=_dist(ious),
        overlap_ratio_dist=_dist(ovs),
        n_mergeable_if_available=int(sum(1 for r in step4_rows if r["mergeable_if_available"])),
        n_smoking_gun_fwd_claimed_AND_mergeable=int(smoking_gun),
        n_fwd_already_matched=int(sum(1 for r in step4_rows if r["fwd_already_matched_to_bwd"] is not None)),
        # dup-key-weighted (a pair generating many dup keys counts proportionally)
        dupkeys_from_mergeable_pairs=int(sum(r["dup_keys"] for r in step4_rows if r["mergeable_if_available"])),
        dupkeys_from_smoking_gun=int(sum(r["dup_keys"] for r in step4_rows
                                         if r["mergeable_if_available"] and r["fwd_already_matched_to_bwd"] is not None)),
        rows=sorted(step4_rows, key=lambda r: -r["dup_keys"]),
    )

    # ============ STEP 5 — G1-copresent / H2 eligible_unmatched overlap ============
    # (a) H2 eligible_unmatched bucket, computed on THIS stage_5 (same code path as h2_orphan_audit)
    lut5 = _lookup(s5)
    ids5 = list(lut5)
    orph5 = [t for t in ids5 if t >= ORPHAN_ID_START]
    nonorph5 = [t for t in ids5 if t < ORPHAN_ID_START]
    h2_bucket = {}
    for o in orph5:
        best_ratio = 0.0; best_elig_iou = -1.0
        for f in nonorph5:
            mi, n, orr = _mean_iou_overlap(lut5[f], lut5[o])
            best_ratio = max(best_ratio, orr)
            if orr >= MERGE_MIN_OVERLAP_RATIO:
                best_elig_iou = max(best_elig_iou, mi)
        if best_ratio == 0:
            h2_bucket[o] = "no_overlap"
        elif best_ratio < MERGE_MIN_OVERLAP_RATIO:
            h2_bucket[o] = "overlap_below_ratio"
        elif best_elig_iou < MERGE_IOU_THRESH:
            h2_bucket[o] = "iou_below_thresh"
        else:
            h2_bucket[o] = "eligible_unmatched"

    dup_orphans = set(o for pair in fwd_orphan_pairs for o in pair if classify_ns(o) == "orphan")
    # also orphans appearing in ANY dup pair (orphan-orphan included)
    all_dup_orphans = set(t for k, tids in dup_track_sets.items() for t in tids if classify_ns(t) == "orphan")
    eligible_unmatched_orphans = set(o for o, b in h2_bucket.items() if b == "eligible_unmatched")

    R["step5a_h2"] = dict(
        h2_bucket_counts={b: sum(1 for v in h2_bucket.values() if v == b)
                          for b in ["no_overlap", "overlap_below_ratio", "iou_below_thresh", "eligible_unmatched"]},
        n_dup_generating_orphans=len(all_dup_orphans),
        n_eligible_unmatched=len(eligible_unmatched_orphans),
        dup_orphans_in_eligible_unmatched=sorted(all_dup_orphans & eligible_unmatched_orphans),
        n_overlap=len(all_dup_orphans & eligible_unmatched_orphans),
        per_dup_orphan_bucket={int(o): h2_bucket.get(o) for o in sorted(all_dup_orphans)},
    )

    # (b) owner-TRUE co-present pairs (A2-ii). Build the set of track ids the owner marked co-present.
    copresent_ids = set()
    copresent_pairs = set()
    if A2_COPRESENT.exists():
        cp = pd.read_csv(A2_COPRESENT)
        for r in cp.itertuples(index=False):
            copresent_ids.add(int(r.tail_id))
            copresent_ids.add(int(r.true_head_id))
            copresent_pairs.add(tuple(sorted((int(r.tail_id), int(r.true_head_id)))))
    # how many duplicate-generating fwd_ids / orphan_ids appear in the owner co-present id-set
    dup_fwd_ids = set(t for k, tids in dup_track_sets.items() for t in tids if classify_ns(t) == "fwd")
    R["step5b_copresent"] = dict(
        copresent_csv=str(A2_COPRESENT),
        n_copresent_events=int(len(pd.read_csv(A2_COPRESENT))) if A2_COPRESENT.exists() else 0,
        n_copresent_distinct_ids=len(copresent_ids),
        dup_fwd_ids_in_copresent=sorted(dup_fwd_ids & copresent_ids),
        n_dup_fwd_ids_in_copresent=len(dup_fwd_ids & copresent_ids),
        dup_orphan_ids_in_copresent=sorted(all_dup_orphans & copresent_ids),
        n_dup_orphan_ids_in_copresent=len(all_dup_orphans & copresent_ids),
        note=("co-present ids are stage_9-substrate track ids; fwd-canonical small ids are stage-stable, "
              "orphan 200xxx ids may be relabelled by stage_6+ — orphan overlap is namespace-approximate."),
    )

    # write artifacts
    (OUT_DIR / "s1_audit.json").write_text(json.dumps(R, indent=2, default=str))
    pd.DataFrame(R["step4_mergeability"]["rows"]).to_csv(OUT_DIR / "s1_fwd_orphan_pairs.csv", index=False)
    print(json.dumps(R, indent=2, default=str))


if __name__ == "__main__":
    main()

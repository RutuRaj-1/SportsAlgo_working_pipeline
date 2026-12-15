#!/usr/bin/env python
"""Phase 4A — stored visibility statistics, part-embedding redundancy, similarity / margin distributions and
small-player eligibility (READ-ONLY; run on a scratch copy of the store).
Usage: python scripts/probe_bpbreid/p4a_feature_stats.py <store_root>
"""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, ".")
root = Path(sys.argv[1]) / "matches"
JOBS = [("match_5e40ba80", "job_e9f2f4b9", "night"), ("match_9eacf882", "job_b582a02f", "day"), ("match_a09ff1b0", "job_d64aec91", "night_trial4")]
rng = np.random.default_rng(0)
out = {}
for mid, jid, label in JOBS:
    d = root / mid / "outputs" / jid
    f = pq.ParquetFile(d / "stage_2b_embeddings.parquet")
    sch = f.schema_arrow
    t = f.read(columns=["frame_id", "det_idx", "embed_valid", "embed_skip_reason", "part_visibility"]).to_pandas()
    vis = np.stack(t.part_visibility.to_numpy()).astype(np.float32); valid = t.embed_valid.to_numpy()
    r = {"rows": len(t), "valid": int(valid.sum()), "visibility_field": str(sch.field("part_visibility").type),
         "visibility_size_meta": (sch.field("part_visibility").metadata or {}).get(b"size", b"").decode(),
         "vis_shape": list(vis.shape), "min": float(vis.min()), "max": float(vis.max()), "mean": round(float(vis.mean()), 6),
         "p50_p99": [float(np.percentile(vis, 50)), float(np.percentile(vis, 99))],
         "non_finite": int((~np.isfinite(vis)).sum()), "all_zero_rows": int((vis.sum(1) == 0).sum()),
         "nonzero_rows": int((vis.sum(1) > 0).sum()), "nonzero_rows_valid": int((vis[valid].sum(1) > 0).sum()),
         "nonzero_rows_invalid": int((vis[~valid].sum(1) > 0).sum()),
         "per_part_nonzero_rows": (vis > 0).sum(0).tolist(), "unique_values": np.unique(vis).tolist()[:6],
         "skip_reasons": dict(Counter(t.embed_skip_reason[~valid]).most_common())}
    # part redundancy on a sample of valid rows
    idx = np.flatnonzero(valid); pick = rng.choice(idx, size=min(1500, len(idx)), replace=False)
    emb = pq.read_table(d / "stage_2b_embeddings.parquet", columns=["embedding"]).column("embedding").take(pick).to_pylist()
    E = np.asarray(emb, dtype=np.float32).reshape(len(pick), 6, 512)
    E = E / np.linalg.norm(E, axis=2, keepdims=True)
    intra = np.einsum("nkd,njd->nkj", E, E)[:, ~np.eye(6, dtype=bool)].mean(1)
    a, b = rng.choice(len(pick), 2000), rng.choice(len(pick), 2000)
    cross_same_part = np.einsum("nkd,nkd->nk", E[a], E[b]).mean(1)
    r["part_redundancy"] = {"intra_row_mean_cos_between_parts_p5_p50_p95": np.round(np.percentile(intra, [5, 50, 95]), 4).tolist(),
                            "random_pair_mean_part_cos_p5_p50_p95": np.round(np.percentile(cross_same_part, [5, 50, 95]), 4).tolist()}
    # small-player eligibility (genuine Stage 9 rows joined to Stage 2b validity)
    s9 = pq.read_table(d / "stage_9_final.parquet").to_pandas()
    g = s9[~s9.is_synthetic].merge(t[["frame_id", "det_idx", "embed_valid", "embed_skip_reason"]], left_on=["frame_id", "src_det_idx"], right_on=["frame_id", "det_idx"], how="left")
    g["h"] = g.y2 - g.y1
    bins = [0, 48, 64, 80, 96, 128, 192, 10000]
    g["hb"] = pd.cut(g.h, bins, right=False)
    tab = g.groupby("hb", observed=False).agg(rows=("h", "size"), valid_embed=("embed_valid", lambda s: int(s.fillna(False).sum())))
    r["genuine_rows_by_height"] = {str(k): {"rows": int(v.rows), "valid_embedding": int(v.valid_embed)} for k, v in tab.iterrows()}
    per_trk = g.groupby("track_id").agg(max_h=("h", "max"), any_valid=("embed_valid", lambda s: bool(s.fillna(False).any())), n=("h", "size"),
                                         n_ge96=("h", lambda s: int((s >= 96).sum())))
    r["tracklets"] = {"total": len(per_trk), "with_any_valid_embedding": int(per_trk.any_valid.sum()),
                      "with_no_genuine_row_ge_96px": int((per_trk.n_ge96 == 0).sum()),
                      "max_h_ge80_lt96": int(((per_trk.max_h >= 80) & (per_trk.max_h < 96)).sum()),
                      "max_h_ge64_lt80": int(((per_trk.max_h >= 64) & (per_trk.max_h < 80)).sum()),
                      "max_h_lt64": int((per_trk.max_h < 64).sum())}
    ev_path = d / "identity" / "evidence_samples" / "manifest.json"
    if ev_path.is_file():
        ev = json.loads(ev_path.read_bytes())
        st = Counter(x["evidence_status"] for x in ev["tracklets"])
        noelig = {int(x["source_track_id"]) for x in ev["tracklets"] if x["evidence_status"] == "NO_ELIGIBLE_OBSERVATIONS"}
        r["evidence"] = {"status": dict(st), "no_eligible_but_has_valid_embedding": int(per_trk.loc[per_trk.index.isin(noelig)].any_valid.sum()),
                         "no_eligible_with_some_row_ge_96px": int((per_trk.loc[per_trk.index.isin(noelig)].n_ge96 > 0).sum())}
    # similarity distributions from the latest run (if present)
    runs = root / mid / "identity_reconciliation" / "runs"
    if runs.is_dir():
        run = sorted(runs.iterdir())[-1]
        c = [json.loads(l) for l in (run / "candidates.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        cm = [json.loads(l) for l in (run / "comparisons.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        sims = np.array([x["appearance_similarity"] for x in c])
        by_q = {}
        for x in c: by_q.setdefault(x["source_tracklet_id"], []).append(x["appearance_similarity"])
        margins = np.array([sorted(v, reverse=True)[0] - sorted(v, reverse=True)[1] for v in by_q.values() if len(v) > 1])
        csims = np.array([x.get("appearance_similarity") for x in cm if isinstance(x.get("appearance_similarity"), (int, float))])
        r["similarity"] = {"run": run.name, "candidates": len(c),
                           "candidate_sim_p5_p25_p50_p75_p95": np.round(np.percentile(sims, [5, 25, 50, 75, 95]), 4).tolist(),
                           "all_comparisons": len(csims), "comparison_sim_p5_p50_p95": np.round(np.percentile(csims, [5, 50, 95]), 4).tolist() if len(csims) else None,
                           "top1_minus_top2_margin_p10_p50_p90": np.round(np.percentile(margins, [10, 50, 90]), 4).tolist(),
                           "queries_with_margin_lt_0.02": int((margins < 0.02).sum()), "queries_with_2plus": len(margins),
                           "ambiguous": sum(x["ambiguity_flag"] for x in c), "comparison_modes": dict(Counter(m for x in c for m in x.get("comparison_modes", [])))}
    out[label] = r
print(json.dumps(out, indent=1, default=str))

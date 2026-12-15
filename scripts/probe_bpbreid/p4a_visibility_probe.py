#!/usr/bin/env python
"""Phase 4A — Swin6 part-visibility diagnostic (READ-ONLY on match data; bounded GPU/CPU probe).

Traces visibility through every stage for a small stratified sample of genuine Stage 2b observations:
  A raw model outputs           B raw pixel-classifier logits / softmax (the visibility source)
  C production wrapper output   D float16 cast (Stage 2b serialisation dtype)
  E stored Stage 2b value       F evidence / memory visibility status
and reports the checkpoint's embedded config and a non-strict weight-loading report (missing / discarded keys).

Uses the PRODUCTION loader (`_load_prtreid_model`), crop geometry (`clamp_crop_box`) and preprocessing
(`_preprocess_crop`) from src/exp_det_track/stage_2b_embed.py. Reads videos and Parquets only; writes nothing
except the JSON report given by --out (put it outside data/).

Run: .venv_sportsalgo/Scripts/python.exe scripts/probe_bpbreid/p4a_visibility_probe.py --out <report.json>
     [--store data/sportsalgo_local] [--per-job 8] [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.exp_det_track.stage_2b_embed import (  # noqa: E402  production code paths
    _extract_parts_and_visibility, _load_prtreid_model, _preprocess_crop, clamp_crop_box,
)
from src.config import REID_INPUT_H, REID_INPUT_W, REID_MIN_BBOX_H  # noqa: E402

JOBS = [("match_5e40ba80", "job_e9f2f4b9", "night"), ("match_9eacf882", "job_b582a02f", "day"),
        ("match_a09ff1b0", "job_d64aec91", "night_trial4")]
CKPT = REPO / "models" / "reid" / "swin6_from_test2_220294995.pth.tar"


def _cfg_dict(node):
    out = {}
    for key in ("backbone", "learnable_attention_enabled", "testing_binary_visibility_score",
                "training_binary_visibility_score", "pooling", "normalization", "last_stride", "dim_reduce",
                "dim_reduce_output", "test_embeddings", "test_use_target_segmentation", "horizontal_stripes",
                "mask_filtering_testing", "mask_filtering_training", "shared_parts_id_classifier"):
        if hasattr(node, key):
            value = getattr(node, key)
            out[key] = value if isinstance(value, (bool, int, float, str, type(None))) else list(value) \
                if isinstance(value, (list, tuple)) else str(value)
    masks = getattr(node, "masks", None)
    if masks is not None:
        out["masks"] = {k: (getattr(masks, k) if isinstance(getattr(masks, k), (bool, int, float, str)) else str(getattr(masks, k)))
                        for k in ("type", "parts_num", "preprocess", "dir", "background_computation_strategy",
                                  "softmax_weight", "mask_filtering_threshold") if hasattr(masks, k)}
    return out


def load_report(model, ckpt):
    state = ckpt.get("state_dict", ckpt)
    model_state = model.state_dict()
    keys = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    matched = [k for k, v in keys.items() if k in model_state and model_state[k].shape == v.shape]
    discarded = sorted(k for k in keys if k not in matched)
    missing = sorted(k for k in model_state if k not in keys or model_state[k].shape != keys[k].shape)
    pix = sorted(k for k in keys if k.startswith("pixel_classifier"))
    return {"checkpoint_keys": len(keys), "model_keys": len(model_state), "matched": len(matched),
            "discarded_from_checkpoint": discarded[:40], "discarded_count": len(discarded),
            "model_params_not_loaded": missing[:40], "not_loaded_count": len(missing),
            "pixel_classifier_keys_in_checkpoint": pix,
            "pixel_classifier_loaded": bool(pix) and all(k in matched for k in pix)}


def sample_rows(store: Path, mid: str, jid: str, per_job: int):
    out_dir = store / "matches" / mid / "outputs" / jid
    s2b = pq.read_table(out_dir / "stage_2b_embeddings.parquet",
                        columns=["frame_id", "det_idx", "embed_valid", "part_visibility", "embedding"]).to_pandas()
    nms = pq.read_table(out_dir / "stage_2_nms_detections.parquet").to_pandas()
    nms = nms[nms["nms_kept"]] if "nms_kept" in nms else nms
    df = s2b[s2b.embed_valid].merge(nms[["frame_id", "det_idx", "x1", "y1", "x2", "y2"]], on=["frame_id", "det_idx"])
    df["h"] = df.y2 - df.y1
    df["vis_sum"] = df.part_visibility.map(lambda v: float(np.asarray(v, dtype=np.float32).sum()))
    picks = list(df[df.vis_sum > 0].index[:3])  # every stored non-zero example first (if any)
    rest = df.drop(index=picks)
    qs = np.linspace(0.02, 0.98, max(1, per_job - len(picks)))
    for q in qs:
        target = rest.h.quantile(q)
        idx = (rest.h - target).abs().idxmin()
        picks.append(idx)
        rest = rest.drop(index=idx)
    return out_dir, df.loc[picks]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--store", default=str(REPO / "data" / "sportsalgo_local"))
    ap.add_argument("--per-job", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    store, device = Path(args.store), torch.device(args.device)
    report = {"device": str(device), "torch": torch.__version__,
              "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None}
    import prtreid, timm  # noqa: E401
    report["versions"] = {"prtreid": getattr(prtreid, "__version__", "unknown"), "timm": timm.__version__,
                          "numpy": np.__version__, "opencv": cv2.__version__}
    t0 = time.perf_counter()
    ckpt = torch.load(str(CKPT), map_location="cpu", weights_only=False)
    cfg = ckpt.get("config")
    report["checkpoint"] = {"path": str(CKPT.relative_to(REPO)), "top_level_keys": sorted(ckpt.keys()),
                            "embedded_config": _cfg_dict(cfg.model.bpbreid) if cfg is not None else None,
                            "epoch": ckpt.get("epoch")}
    model, num_parts, embed_dim = _load_prtreid_model(CKPT, Path("unused_hrnet.pth"), device)
    report["load_seconds"] = round(time.perf_counter() - t0, 2)
    report["load_report"] = load_report(model, ckpt)
    report["model_flags"] = {k: getattr(model, k, None) for k in (
        "learnable_attention_enabled", "testing_binary_visibility_score", "training_binary_visibility_score",
        "horizontal_stripes", "test_use_target_segmentation", "parts_num")}
    report["num_parts"], report["embed_dim"] = num_parts, embed_dim
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    samples = []
    for mid, jid, label in JOBS:
        out_dir, rows = sample_rows(store, mid, jid, args.per_job)
        video = next((store / "matches" / mid / "input" / "video").glob("original_video.*"))
        cap = cv2.VideoCapture(str(video))
        for _, row in rows.sort_values("frame_id").iterrows():
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(row.frame_id))
            ok, frame = cap.read()
            if not ok:
                samples.append({"job": label, "frame_id": int(row.frame_id), "error": "decode_failed"})
                continue
            fh, fw = frame.shape[:2]
            cx1, cy1, cx2, cy2 = clamp_crop_box(row.x1, row.y1, row.x2, row.y2, fw, fh)
            chw = _preprocess_crop(frame[cy1:cy2, cx1:cx2], REID_INPUT_H, REID_INPUT_W)
            with torch.no_grad():
                out = model(torch.from_numpy(chw[None]).to(device, dtype=torch.float32))
            emb_t, vis_t = _extract_parts_and_visibility(out, num_parts, embed_dim)  # C
            raw_vis = out[1]
            logits = out[5]  # pixels_cls_scores [1, K+1, Hf, Wf] (None without learnable attention)
            entry = {"job": label, "frame_id": int(row.frame_id), "det_idx": int(row.det_idx),
                     "bbox_h": round(float(row.h), 1),
                     "A_raw_visibility_keys": {k: (list(v.shape), str(v.dtype)) for k, v in raw_vis.items()},
                     "A_raw_visibility_values": {k: v[0].float().cpu().tolist() for k, v in raw_vis.items()},
                     "C_wrapper_visibility": vis_t[0].cpu().tolist(),
                     "D_float16": vis_t[0].cpu().numpy().astype(np.float16).astype(float).tolist(),
                     "E_stored_stage2b": np.asarray(row.part_visibility, dtype=np.float32).tolist()}
            if logits is not None:
                prob = torch.softmax(logits.float(), dim=1)[0]  # [K+1, Hf, Wf]
                arg = prob.argmax(dim=0)
                entry["B_logits_shape"] = list(logits.shape)
                entry["B_argmax_class_fraction"] = [round(float((arg == k).float().mean()), 4) for k in range(prob.shape[0])]
                entry["B_max_prob_per_class"] = [round(float(prob[k].max()), 4) for k in range(prob.shape[0])]
                entry["B_mean_prob_per_class"] = [round(float(prob[k].mean()), 4) for k in range(prob.shape[0])]
            stored = np.asarray(row.embedding, dtype=np.float32)
            recomputed = emb_t[0].reshape(-1).cpu().numpy()
            entry["embedding_reproduction_cosine"] = round(float(stored @ recomputed / (np.linalg.norm(stored) * np.linalg.norm(recomputed) + 1e-12)), 5)
            samples.append(entry)
        cap.release()
    report["samples"] = samples
    report["probe_seconds"] = round(time.perf_counter() - t0, 2)
    if device.type == "cuda":
        report["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    report["min_bbox_h_gate"] = REID_MIN_BBOX_H
    Path(args.out).write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("device", "load_report", "model_flags", "num_parts", "embed_dim",
                                             "probe_seconds")}, default=str))


if __name__ == "__main__":
    main()

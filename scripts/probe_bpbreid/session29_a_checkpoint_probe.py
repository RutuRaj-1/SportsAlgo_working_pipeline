#!/usr/bin/env python3
"""
Session-29 Part A — Phase-2 Swin-B checkpoint probe (MEASUREMENT-ONLY, CPU-ok).

Reads the two epoch-120 cross-split checkpoints from the sibling `training_reid`
repo and reports, per checkpoint, the AUTHORITATIVE part-count / embed-dim from
the embedded config, cross-checked against state-dict tensor shapes and (if
present) the already-extracted fine-tuned tracklet_mean .npy shape. Also pulls
the held-out rank1/mAP/ssmd that training stored in the checkpoint dict.

No model is built here (no local bpbreid/torchreid checkout) — the config +
state-dict + real extracted-embedding triple is the authoritative K/D read per
the spec. Nothing is written; no src/config/gate/default touched.

Run:
  ./.venv/Scripts/python.exe scripts/probe_bpbreid/session29_a_checkpoint_probe.py
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import torch

TRAIN_REID = r"D:\SportsAlgo\training_reid"

CKPTS = {
    "from_test1 (train_test1_eval_test2, job-542081001; eval on test2)":
        TRAIN_REID + r"\data\phase2_runs\train_test1_eval_test2_swin_b_full_20260709_082613"
        r"\542081001\2026_07_09_08_26_18_26S43c41ab9-99b6-49cc-9a4b-9536e27220a6model"
        r"\job-542081001_120_model.pth.tar",
    "from_test2 (train_test2_eval_test1, job-390549449; eval on test1)":
        TRAIN_REID + r"\data\phase2_runs\train_test2_eval_test1_swin_b_full_20260709_080429"
        r"\390549449\2026_07_09_08_04_35_04S529e15cf-8f60-4cce-924f-62090f4508b2model"
        r"\job-390549449_120_model.pth.tar",
}

# Optional cross-check: fine-tuned tracklet_mean .npy already extracted by the
# training repo (present inside phase2_results_and_checkpoints.tar.gz). Point this
# at an extracted dir if you have one; skipped silently if absent.
FT_MEAN_GLOB = None  # e.g. r"<scratch>\data\embeddings\*\tracklet_means\*.npy"


def cfg_get(cfg, dotted, default="<absent>"):
    o = cfg
    for p in dotted.split("."):
        try:
            o = o[p] if isinstance(o, dict) else getattr(o, p)
        except Exception:
            return default
    return o


def probe(name: str, path: str) -> None:
    print("=" * 80)
    print(name)
    print("  " + os.path.basename(path))
    print("=" * 80)
    ck = torch.load(path, map_location="cpu", weights_only=False)

    # A.2 — held-out metrics stored by training in the checkpoint dict
    if isinstance(ck, dict):
        for k in ("epoch", "rank1", "mAP", "ssmd"):
            if k in ck:
                try:
                    print(f"  [A.2 metric] {k} = {float(ck[k]):.4f}")
                except (TypeError, ValueError):
                    print(f"  [A.2 metric] {k} = {ck[k]}")

    # A.1 — authoritative embedded config
    cfg = ck.get("config") if isinstance(ck, dict) else None
    print("  -- embedded config (authoritative) --")
    if cfg is None:
        print("    NO embedded config (would fall back to state-dict inference)")
    else:
        for key in (
            "model.bpbreid.backbone",
            "model.bpbreid.masks.parts_num",
            "model.bpbreid.masks.parts_names",
            "model.bpbreid.dim_reduce_output",
            "model.bpbreid.test_embeddings",
            "model.bpbreid.learnable_attention_enabled",
            "model.bpbreid.mask_filtering_testing",
            "model.bpbreid.pooling",
            "model.bpbreid.normalization",
            "model.bpbreid.last_stride",
        ):
            print(f"    {key} = {cfg_get(cfg, key)}")

    # A.1 — state-dict cross-check of K and D
    sd = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
    for k, v in sd.items():
        if k.endswith("pixel_classifier.classifier.weight") and hasattr(v, "shape"):
            print(f"  -- state-dict K: {k} {tuple(v.shape)} => K = {v.shape[0] - 1}")
        if k.endswith("parts_after_pooling_dim_reduce.layers.0.weight") and hasattr(v, "shape"):
            print(f"  -- state-dict D: {k} {tuple(v.shape)} => D = {v.shape[0]} (backbone C={v.shape[1]})")
    print()


def main() -> None:
    for name, path in CKPTS.items():
        if not os.path.exists(path):
            print(f"[MISSING] {path}")
            continue
        probe(name, path)

    if FT_MEAN_GLOB:
        for npy in glob.glob(FT_MEAN_GLOB):
            a = np.load(npy)
            print(f"[ft cross-check] {os.path.basename(npy)} shape (K,D) = {a.shape} dtype {a.dtype}")


if __name__ == "__main__":
    main()

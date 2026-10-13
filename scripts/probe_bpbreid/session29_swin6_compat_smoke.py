#!/usr/bin/env python3
"""
Session-29 Phase-1 — prtreid <-> torchreid swin6 checkpoint COMPAT SMOKE (go/no-go).

Registers a swin_b backbone in prtreid's model factory (ported verbatim from the training-repo
TimmSwinBackbone), builds prtreid's BPBreID with the checkpoint's embedded config, then reports:
  1. STRICT per-layer key accounting (loaded / shape-mismatch / missing / unexpected), no silent drop.
  2. That prtreid's production loader (load_pretrained_weights) completes.
  3. Forward one (1,3,384,128) dummy -> embeddings['parts'] (1,6,512) + visibility['parts'] (1,6).

MEASUREMENT-ONLY, CPU, no src/config edit. The swin_b registration is a RUNTIME monkey-patch of
prtreid.models.__model_factory scoped to this process only. Nothing is written to prtreid or fv src.

Run: ./.venv/Scripts/python.exe scripts/probe_bpbreid/session29_swin6_compat_smoke.py
"""
from __future__ import annotations

import collections
import sys

import torch
from torch import nn

CKPTS = {
    "from_test1_542081001":
        r"D:\SportsAlgo\training_reid\data\phase2_runs\train_test1_eval_test2_swin_b_full_20260709_082613"
        r"\542081001\2026_07_09_08_26_18_26S43c41ab9-99b6-49cc-9a4b-9536e27220a6model"
        r"\job-542081001_120_model.pth.tar",
    "from_test2_390549449":
        r"D:\SportsAlgo\training_reid\data\phase2_runs\train_test2_eval_test1_swin_b_full_20260709_080429"
        r"\390549449\2026_07_09_08_04_35_04S529e15cf-8f60-4cce-924f-62090f4508b2model"
        r"\job-390549449_120_model.pth.tar",
}
# default to first; overridable by CLI name (from_test1_542081001 / from_test2_390549449)
CKPT = CKPTS["from_test1_542081001"]
if len(sys.argv) > 1 and sys.argv[1] in CKPTS:
    CKPT = CKPTS[sys.argv[1]]


# --- ported VERBATIM from training_reid/runpod/phase2_train_bpbreid.sh (the swin.py it writes) ---
class TimmSwinBackbone(nn.Module):
    """timm Swin-B wrapper returning NCHW spatial features for BPBreID."""

    def __init__(self, model_name="swin_base_patch4_window12_384", pretrained=True, **kwargs):
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise ImportError("timm is required for the Swin-B BPBreID backbone") from exc

        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            img_size=(384, 128),
            features_only=True,
            out_indices=(-1,),
        )
        channels = self.model.feature_info.channels()[-1]
        self.feature_dim = int(channels)

    def forward(self, x):
        y = self.model(x)[-1]
        if y.ndim != 4:
            raise RuntimeError(f"Expected Swin feature map with 4 dims, got {tuple(y.shape)}")
        if y.shape[1] != self.feature_dim and y.shape[-1] == self.feature_dim:
            y = y.permute(0, 3, 1, 2).contiguous()
        return y


def swin_b(num_classes, loss="softmax", pretrained=True, **kwargs):
    return TimmSwinBackbone(pretrained=pretrained, **kwargs)


def register_swin_b() -> None:
    import prtreid.models as M
    mf = getattr(M, "__model_factory")
    mf["swin_b"] = swin_b
    assert "swin_b" in getattr(M, "__model_factory"), "swin_b registration failed"
    print("  registered swin_b in prtreid.models.__model_factory")


def categorize(keys):
    c = collections.Counter(k.split(".")[0] for k in keys)
    return dict(sorted(c.items(), key=lambda x: -x[1]))


def main() -> int:
    print("=" * 82)
    print("SESSION-29 PHASE-1 — swin6 prtreid<->torchreid COMPAT SMOKE")
    print("=" * 82)
    register_swin_b()

    from prtreid.models import build_model
    from prtreid.utils import load_pretrained_weights

    print(f"\n[1] load checkpoint: {CKPT.split(chr(92))[-1]}")
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    sd_raw = ckpt.get("state_dict", ckpt)
    # strip DataParallel 'module.' prefix
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd_raw.items()}
    cfg = ckpt["config"]
    bpb = cfg.model.bpbreid
    print(f"    embedded cfg: backbone={bpb.backbone} parts_num={bpb.masks.parts_num} "
          f"dim_reduce_output={bpb.dim_reduce_output} learnable_attention={bpb.learnable_attention_enabled}")

    # mirror fv _load_prtreid_model build; num_classes=11 to MATCH the checkpoint id-heads
    # (production uses num_classes=1 and discards id/team/role heads by design — see note below)
    cfg.model.pretrained = False
    bpb.hrnet_pretrained_path = "unused_for_swin/"
    print("\n[2] build prtreid BPBreID (backbone=swin_b, num_classes=11, CPU)")
    model = build_model(
        name="bpbreid",
        loss="part_based",
        pretrained=False,
        num_classes=11,
        use_gpu=False,
        pooling=bpb.pooling,
        normalization=bpb.normalization,
        last_stride=bpb.last_stride,
        config=cfg,
    )
    model.eval()

    # ---- [3] STRICT key accounting (the "no silent drop/rename" ground truth) ----
    msd = model.state_dict()
    mkeys, ckeys = set(msd), set(sd)
    common = mkeys & ckeys
    loaded = {k for k in common if tuple(msd[k].shape) == tuple(sd[k].shape)}
    shape_mismatch = {k: (tuple(msd[k].shape), tuple(sd[k].shape)) for k in common
                      if tuple(msd[k].shape) != tuple(sd[k].shape)}
    missing = mkeys - ckeys      # in model, absent from checkpoint
    unexpected = ckeys - mkeys   # in checkpoint, absent from model

    print("\n[3] STRICT key accounting (model built num_classes=11 vs checkpoint)")
    print(f"    model tensors: {len(mkeys)}   checkpoint tensors: {len(ckeys)}")
    print(f"    LOADED (name+shape match): {len(loaded)}")
    print(f"    SHAPE-MISMATCH:            {len(shape_mismatch)}")
    print(f"    MISSING (model, not ckpt): {len(missing)}")
    print(f"    UNEXPECTED (ckpt, not model): {len(unexpected)}")
    print(f"    loaded by submodule: {categorize(loaded)}")
    if shape_mismatch:
        print("    !! SHAPE-MISMATCH detail:")
        for k, (a, b) in list(shape_mismatch.items())[:20]:
            print(f"       {k}: model{a} vs ckpt{b}")
    if missing:
        print(f"    !! MISSING by submodule: {categorize(missing)}")
        for k in list(sorted(missing))[:20]:
            print(f"       missing: {k} {tuple(msd[k].shape)}")
    if unexpected:
        print(f"    !! UNEXPECTED by submodule: {categorize(unexpected)}")
        for k in list(sorted(unexpected))[:20]:
            print(f"       unexpected: {k} {tuple(sd[k].shape)}")

    backbone_ckpt = {k for k in ckeys if k.startswith("backbone_appearance_feature_extractor")}
    backbone_loaded = {k for k in loaded if k.startswith("backbone_appearance_feature_extractor")}
    print(f"    BACKBONE keys: ckpt={len(backbone_ckpt)} loaded={len(backbone_loaded)} "
          f"(unexpected backbone={len(backbone_ckpt - loaded)})")

    # ---- [4] production loader completes ----
    print("\n[4] prtreid load_pretrained_weights (production loader) ...")
    load_pretrained_weights(model, CKPT)
    print("    load_pretrained_weights returned OK")

    # ---- [5] forward probe ----
    print("\n[5] forward probe (1,3,384,128) ...")
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 384, 128))
    emb = out[0]
    vis = out[1]
    emb_parts = emb["parts"] if isinstance(emb, dict) else None
    vis_parts = vis.get("parts") if isinstance(vis, dict) else None
    print(f"    output tuple len={len(out)}")
    print(f"    embeddings['parts'] shape = {tuple(emb_parts.shape) if emb_parts is not None else None}")
    print(f"    visibility['parts'] shape = {tuple(vis_parts.shape) if vis_parts is not None else None}")

    # ---- verdict ----
    ok_keys = (len(shape_mismatch) == 0 and len(backbone_ckpt - loaded) == 0
               and len(unexpected) == 0)
    ok_emb = emb_parts is not None and tuple(emb_parts.shape) == (1, 6, 512)
    ok_vis = vis_parts is not None and tuple(vis_parts.shape) == (1, 6)
    verdict = "GO" if (ok_keys and ok_emb and ok_vis) else "STOP"
    print("\n" + "=" * 82)
    print(f"VERDICT: {verdict}   (keys_clean={ok_keys} emb_shape_ok={ok_emb} vis_shape_ok={ok_vis})")
    print("=" * 82)
    return 0 if verdict == "GO" else 2


if __name__ == "__main__":
    sys.exit(main())

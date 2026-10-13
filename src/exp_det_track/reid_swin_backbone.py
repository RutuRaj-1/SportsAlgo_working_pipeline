"""
Swin-B backbone registration for the prtreid BPBreID factory (§9 in-domain arms).

The §9 checkpoints use a `swin_b` backbone that prtreid's model factory does not ship. This module
ports the exact timm Swin wrapper the checkpoints were trained with (training_reid's
`runpod/phase2_train_bpbreid.sh`) and registers it in `prtreid.models.__model_factory` so
`models.build_model("swin_b", ...)` — which prtreid's BPBreID calls to build its backbone —
resolves it. Verified byte-for-byte key-compatible with both epoch-120 checkpoints in
docs/data/changes/2026-07-09_session29_swin6_compat_smoke.md (420/420 tensors, backbone 325/325).

Called ONLY from Stage-2b `_load_prtreid_model` when the checkpoint's backbone is `swin_b`
(REID_SWIN_BACKENDS). The HRNet arms never import this, so the default/OFF path never touches timm.
Registration is idempotent and process-local (mutates the in-memory factory dict only).
"""
from __future__ import annotations

from torch import nn


class TimmSwinBackbone(nn.Module):
    """timm Swin-B wrapper returning NCHW spatial features for BPBreID.

    Ported verbatim from the training checkpoint's backbone. `img_size=(384, 128)` is mandatory —
    the stock swin_base_patch4_window12_384 expects 384x384 and fails on BPBreID's 384x128 crops.
    """

    def __init__(self, model_name="swin_base_patch4_window12_384", pretrained=True, **kwargs):
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise ImportError(
                "timm is required for the Swin-B BPBreID backbone (REID_BACKEND=bpbreid_swin6_*). "
                "Install with: pip install --no-deps 'timm>=1.0.0'"
            ) from exc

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
    # prtreid's build_model passes num_classes/loss/last_stride/dim_reduction_* as kwargs; the
    # backbone ignores them (they drive the bpbreid head, not the timm feature extractor).
    return TimmSwinBackbone(pretrained=pretrained, **kwargs)


def register_swin_b() -> None:
    """Idempotently register `swin_b` in prtreid's model factory. Process-local, no package edit."""
    import prtreid.models as M

    factory = getattr(M, "__model_factory")
    if factory.get("swin_b") is not swin_b:
        factory["swin_b"] = swin_b

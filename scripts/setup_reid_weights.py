#!/usr/bin/env python3
"""
scripts/setup_reid_weights.py — Stage 2b weight setup for PRTreID SoccerNet baseline.

Run this ONCE on the pod (or dev machine) before the first Stage 2b run.
It installs prtreid, downloads and MD5-verifies both Zenodo checkpoints,
then probes the model to confirm EMBED_DIM / NUM_PARTS and prints the
.env lines to pin them.

Usage:
    python scripts/setup_reid_weights.py [--model-dir models/reid]

Zenodo checksums (locked in REID_BUILD_SPEC.md):
    prtreid-soccernet-baseline.pth.tar  MD5 9633825232bc89f23a94522c5561650e
    hrnetv2_w32_imagenet_pretrained.pth MD5 58ea12b0420aa3adaa2f74114c9f9721
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import urllib.request
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
# Single source of truth for paths + integrity (size + sha256 head) + download sources.
from src.config import REID_WEIGHT_REGISTRY  # noqa: E402

_ARTIFACTS = [
    {
        "name": "prtreid-soccernet-baseline.pth.tar",
        "url": "https://zenodo.org/records/10653453/files/prtreid-soccernet-baseline.pth.tar",
        "md5": "9633825232bc89f23a94522c5561650e",
        "size_mb": 396.3,
    },
    {
        "name": "hrnetv2_w32_imagenet_pretrained.pth",
        "url": "https://zenodo.org/records/10604211/files/hrnetv2_w32_imagenet_pretrained.pth",
        "md5": "58ea12b0420aa3adaa2f74114c9f9721",
        "size_mb": 165.6,
    },
]


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_head(path: Path, n_hex: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:n_hex]


def _verify_size_sha(path: Path, size: int, sha256_head: str) -> None:
    """Integrity: exact byte size + sha256 head. LOUD-FAIL on mismatch (no fabricated MD5)."""
    if not path.exists():
        raise RuntimeError(f"INTEGRITY FAIL: missing weight {path}")
    actual_size = path.stat().st_size
    if actual_size != size:
        raise RuntimeError(f"INTEGRITY FAIL: {path.name} size expected={size} got={actual_size}")
    actual_sha = _sha256_head(path)
    if actual_sha != sha256_head:
        raise RuntimeError(f"INTEGRITY FAIL: {path.name} sha256_head expected={sha256_head} got={actual_sha}")
    print(f"  OK  {path.name}  size={actual_size}  sha256_head={actual_sha}")


def _gdown_pull(gdrive_id: str, dst: Path) -> None:
    """Pull a single file from Google Drive by id (unattended). prtreid's runtime deps include
    gdown; if absent, loud-fail with the fix command."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        import gdown
    except ImportError as e:
        raise RuntimeError(
            f"gdown not installed (needed to pull {dst.name}). Install with: pip install gdown\n{e}"
        )
    print(f"  Downloading {dst.name} from GDrive id={gdrive_id} ...")
    gdown.download(id=gdrive_id, output=str(dst), quiet=False)


def _ensure_bpbreid_arm(wkey: str, model_dir: Path) -> Path:
    """Ensure a BPBReID arm checkpoint exists + passes size+sha (pull via gdown if missing)."""
    reg = REID_WEIGHT_REGISTRY[wkey]
    path = model_dir / Path(reg["path"]).name
    if not path.exists():
        if not reg.get("gdrive_id"):
            raise RuntimeError(f"INTEGRITY FAIL: {path} missing and no gdrive_id in registry for {wkey}")
        _gdown_pull(reg["gdrive_id"], path)
    _verify_size_sha(path, reg["size"], reg["sha256_head"])
    return path


def _download(url: str, dst: Path, size_mb: float) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"  Downloading {dst.name} ({size_mb:.0f} MB) ...")

    def _progress(count, block_size, total_size):
        if total_size > 0 and count % 500 == 0:
            pct = min(100.0, count * block_size * 100.0 / total_size)
            print(f"    {pct:.1f}%", flush=True)

    urllib.request.urlretrieve(url, str(dst), reporthook=_progress)
    print(f"  Done: {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


def _ensure_artifact(artifact: dict, model_dir: Path) -> Path:
    path = model_dir / artifact["name"]
    if path.exists():
        print(f"  {artifact['name']}: exists, verifying MD5 ...")
        actual = _md5(path)
        if actual != artifact["md5"]:
            raise RuntimeError(
                f"MD5 MISMATCH: {artifact['name']}\n"
                f"  expected: {artifact['md5']}\n"
                f"  got:      {actual}\n"
                "Delete the file and re-run to re-download."
            )
        print(f"  {artifact['name']}: MD5 OK ({actual})")
    else:
        _download(artifact["url"], path, artifact["size_mb"])
        actual = _md5(path)
        if actual != artifact["md5"]:
            path.unlink(missing_ok=True)
            raise RuntimeError(
                f"MD5 MISMATCH after download: {artifact['name']}\n"
                f"  expected: {artifact['md5']}\n"
                f"  got:      {actual}\n"
                "File deleted. Check network and re-run."
            )
        print(f"  {artifact['name']}: MD5 verified post-download ({actual})")
    return path


def _install_prtreid() -> None:
    """Install prtreid WITHOUT disturbing the pre-installed CUDA torch/torchvision
    or the headless OpenCV.

    prtreid's declared deps include a bare `torch`, `torchmetrics`, `monai`, an unpinned
    `albumentations` (2.x), and `opencv-python` (GUI build). A plain `pip install prtreid`
    therefore (a) replaces the RunPod base-image CUDA torch with a CPU wheel — silently
    killing all GPU stages — and (b) installs opencv-python next to opencv-python-headless.
    So: install prtreid with --no-deps, then add only the runtime deps the build/load/forward
    path imports, constrained to pin the torch/torchvision already on disk."""
    try:
        from prtreid.models import build_model  # noqa: F401
        from prtreid.utils import load_pretrained_weights  # noqa: F401
        print("  prtreid already importable — skipping install.")
        return
    except ImportError:
        pass

    import tempfile
    import torch

    # Pin torch (and torchvision if present) to the currently-installed version so pip
    # treats them as satisfied and never refetches — protects CUDA wheels on the pod,
    # CPU wheels locally. Strip the +cuXXX local tag; "torch==2.2.0" matches "2.2.0+cu121".
    constraints = [f"torch=={torch.__version__.split('+')[0]}"]
    try:
        import torchvision
        constraints.append(f"torchvision=={torchvision.__version__.split('+')[0]}")
    except ImportError:
        pass
    cfile = Path(tempfile.gettempdir()) / "reid_constraints.txt"
    cfile.write_text("\n".join(constraints) + "\n")
    print(f"  Protecting installed torch/vision via constraints: {constraints}")

    print("  Installing prtreid (--no-deps, from source) ...")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "--no-deps", "--quiet",
        "git+https://github.com/VlSomers/prtreid.git",
    ])

    # Minimal runtime deps prtreid imports on the inference path. opencv-python is
    # deliberately OMITTED (base image ships opencv-python-headless). albumentations is
    # pinned to 1.3.1 — 2.x dropped the `from albumentations import functional` that
    # prtreid's random_occlusion.py needs.
    #
    # monai / wandb / tensorboard are HARD-imported by prtreid.models.build_model and
    # prtreid.utils.load_pretrained_weights (verified by blocking each — all three fail
    # the import). They are NOT optional. The linters prtreid also declares (flake8,
    # isort, yapf) and tb-nightly are NOT imported and are correctly skipped (tensorboard
    # provides the `tensorboard` module tb-nightly would otherwise supply).
    runtime_deps = [
        "yacs", "gdown", "h5py", "tabulate", "Pillow", "six", "future",
        "deepdiff", "albumentations==1.3.1", "torchmetrics==0.10.3",
        "monai", "wandb", "tensorboard", "matplotlib<3.9",
        "pandas", "opencv-python-headless",
    ]
    print("  Installing prtreid runtime deps (torch/vision/opencv protected) ...")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-c", str(cfile), "--quiet", *runtime_deps,
    ])

    try:
        from prtreid.models import build_model  # noqa: F401
        from prtreid.utils import load_pretrained_weights  # noqa: F401
        print("  prtreid import OK.")
    except ImportError as e:
        raise RuntimeError(
            f"prtreid installed but import still fails: {e}\n"
            f"A runtime dependency is missing. Install the named module with:\n"
            f"    pip install -c {cfile} <module>\n"
            "(the -c flag keeps the CUDA torch protected) and re-run this script."
        )


def _probe_model(model_path: Path, hrnet_path: Path) -> tuple[int, int, str]:
    """
    Build BPBreID, load checkpoint, run probe forward pass.
    Returns (num_parts, embed_dim, transform_desc).
    """
    import torch
    from prtreid.models import build_model
    from prtreid.utils import load_pretrained_weights
    from prtreid.scripts.default_config import get_default_config

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Probing on device: {device}")

    # Inspect checkpoint for architecture params
    print("  Inspecting checkpoint ...")
    ckpt = torch.load(str(model_path), map_location="cpu", weights_only=False)

    # Try embedded config first (most reliable)
    embedded_cfg = ckpt.get("config")
    if embedded_cfg is not None and hasattr(embedded_cfg, "model"):
        bpb = embedded_cfg.model.bpbreid
        num_parts = int(bpb.masks.parts_num)
        embed_dim = int(bpb.dim_reduce_output)
        print(f"  Arch from embedded config: num_parts={num_parts}  embed_dim={embed_dim}  "
              f"learnable_attention={bpb.learnable_attention_enabled}  pooling={bpb.pooling}")
        cfg = embedded_cfg
        cfg.model.pretrained = False
        cfg.model.bpbreid.hrnet_pretrained_path = str(hrnet_path.parent) + "/"
    else:
        print("  No embedded config — inspecting state_dict keys ...")
        sd = ckpt.get("state_dict", ckpt)
        num_parts = 0
        embed_dim = 0
        for k, v in sd.items():
            if "pixel_classifier.classifier" in k and "weight" in k and hasattr(v, "shape"):
                num_parts = int(v.shape[0]) - 1
                print(f"    {k}: {tuple(v.shape)} → num_parts={num_parts}")
            if "parts_after_pooling_dim_reduce" in k and "weight" in k and hasattr(v, "shape") and v.ndim == 2:
                embed_dim = int(v.shape[0])
                print(f"    {k}: {tuple(v.shape)} → embed_dim={embed_dim}")
        if num_parts <= 0:
            print("  WARNING: Could not infer num_parts — defaulting to 1")
            num_parts = 1
        if embed_dim <= 0:
            print("  WARNING: Could not infer embed_dim — defaulting to 256")
            embed_dim = 256
        cfg = get_default_config()
        cfg.model.name = "bpbreid"
        cfg.model.pretrained = False
        cfg.model.bpbreid.backbone = "hrnet32"
        cfg.model.bpbreid.masks.parts_num = num_parts
        cfg.model.bpbreid.dim_reduce_output = embed_dim
        cfg.model.bpbreid.hrnet_pretrained_path = str(hrnet_path.parent) + "/"
        cfg.model.bpbreid.learnable_attention_enabled = False
        cfg.model.bpbreid.pooling = "gwap"
        cfg.model.bpbreid.normalization = "identity"
        cfg.model.bpbreid.last_stride = 1

    print(f"  Resolved: num_parts={num_parts}  embed_dim={embed_dim}")

    bpb_cfg = cfg.model.bpbreid
    print(f"  Building BPBreID model: pooling={bpb_cfg.pooling}  norm={bpb_cfg.normalization}  "
          f"last_stride={bpb_cfg.last_stride} ...")
    model = build_model(
        name="bpbreid", loss="part_based", pretrained=False, num_classes=1,
        use_gpu=(device.type == "cuda"),
        pooling=bpb_cfg.pooling,
        normalization=bpb_cfg.normalization,
        last_stride=bpb_cfg.last_stride,
        config=cfg,
    )

    print("  Loading checkpoint (role/team/id heads discarded — expected) ...")
    load_pretrained_weights(model, str(model_path))
    model = model.to(device)
    model.eval()

    print("  Running probe forward pass (384×128) ...")
    probe = torch.zeros(1, 3, 384, 128, device=device)
    with torch.no_grad():
        out = model(probe)

    emb_dict = out[0]
    vis_dict = out[1]
    parts_emb = emb_dict["parts"]   # [1, K, D]
    parts_vis = vis_dict.get("parts")

    confirmed_k = int(parts_emb.shape[1])
    confirmed_d = int(parts_emb.shape[2])
    vis_shape = tuple(parts_vis.shape) if parts_vis is not None else "None"
    print(f"  Probe output: embeddings['parts'] shape={tuple(parts_emb.shape)}  visibility['parts'] shape={vis_shape}")

    if confirmed_k != num_parts or confirmed_d != embed_dim:
        raise RuntimeError(
            f"DIM MISMATCH after probe: inferred ({num_parts}, {embed_dim}) "
            f"but probe gives ({confirmed_k}, {confirmed_d}). Inspect checkpoint."
        )

    # Transform: torchreid uses direct resize (stretch), ImageNet norm
    transform_desc = (
        f"resize_to_{384}x{128}_stretch + normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])"
    )

    del model
    import gc; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("  Model freed.")

    return confirmed_k, confirmed_d, transform_desc


def main() -> None:
    parser = argparse.ArgumentParser(description="Setup PRTreID weights for Stage 2b")
    parser.add_argument("--model-dir", default="models/reid", help="Directory for checkpoint files")
    parser.add_argument("--skip-probe", action="store_true", help="Skip model probe (download+MD5 only)")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    model_dir = repo_root / args.model_dir
    model_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== Stage 2b PRTreID Setup ===\n")

    # 1. Install prtreid
    print("[1/3] Checking prtreid install ...")
    _install_prtreid()

    # 2. Download + verify prtreid + hrnet via Zenodo (real MD5)
    print("\n[2/4] Downloading + MD5-verifying Zenodo checkpoints (prtreid + hrnet) ...")
    paths = {}
    for artifact in _ARTIFACTS:
        paths[artifact["name"]] = _ensure_artifact(artifact, model_dir)

    model_path = paths["prtreid-soccernet-baseline.pth.tar"]
    hrnet_path = paths["hrnetv2_w32_imagenet_pretrained.pth"]

    # 3. Pull BPBReID arms (gdown) + integrity-verify ALL 4 by size + sha256 head (no fabricated MD5)
    print("\n[3/4] Pulling BPBReID arms + verifying ALL checkpoints by size + sha256 head ...")
    _ensure_bpbreid_arm("bpbreid_duke5", model_dir)
    _ensure_bpbreid_arm("bpbreid_occduke8", model_dir)
    print("  --- size+sha verify (all sourced weights) ---")
    for wkey, reg in REID_WEIGHT_REGISTRY.items():
        # Externally-provided weights (e.g. the §9 swin6 arms) have no url/gdrive_id — they are
        # placed on the pod out-of-band and integrity-checked at Stage-2b load, not here. Skip so
        # pod setup does not fail on a weight it was never responsible for fetching.
        if not reg.get("url") and not reg.get("gdrive_id"):
            print(f"  skip {wkey} (externally-provided; verified at Stage-2b load)")
            continue
        _verify_size_sha(model_dir / Path(reg["path"]).name, reg["size"], reg["sha256_head"])

    # 4. CUDA check + optional probe
    print("\n[4/4] Verifying CUDA + (optionally) probing the model ...")
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        dev = torch.cuda.get_device_name(0) if cuda_ok else "CPU-only"
        print(f"  torch={torch.__version__}  cuda_available={cuda_ok}  device={dev}")
    except Exception as e:  # noqa: BLE001
        cuda_ok = False
        print(f"  WARNING: torch import/CUDA check failed: {e}")

    if not args.skip_probe:
        num_parts, embed_dim, transform_desc = _probe_model(model_path, hrnet_path)
        print("\n  .env pins for the default prtreid backend:")
        print(f"    REID_EMBED_ENABLED=1  REID_BACKEND=prtreid")
        print(f"    REID_NUM_PARTS={num_parts}  REID_EMBED_DIM={embed_dim}  REID_INPUT_H=384  REID_INPUT_W=128")
        print(f"    # Transform: {transform_desc}")
    else:
        print("  Probe skipped (--skip-probe).")

    # Final unambiguous READY line for unattended pod setup.
    print("\n" + "=" * 60)
    print(f"READY: CUDA={'yes' if cuda_ok else 'NO'} | all 4 ReID weights verified "
          "(prtreid, hrnet, bpbreid_duke5, bpbreid_occduke8) by size+sha256-head.")
    print("Backends: REID_BACKEND in {prtreid (default), bpbreid_duke5, bpbreid_occduke8}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

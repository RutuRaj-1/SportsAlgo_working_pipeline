#!/usr/bin/env python3
"""
scripts/pod_inputs_s3.py — move the gitignored pipeline inputs through S3.

`git pull` brings the code but NOT the data: the source video and the YOLO weights
live under data/* and models/, which are gitignored. This moves them via S3 so a
fresh pod can fetch them with one command.

Symmetric:
    # on the dev box (has the real files): upload them once
    python scripts/pod_inputs_s3.py push

    # on the pod (after git pull): download them
    python scripts/pod_inputs_s3.py pull

S3 config is read from the environment (same keys as src/jobs.py):
    S3_BUCKET, S3_PREFIX, AWS_REGION, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY
Since the pipeline has no dotenv loader, this script will also read those keys from a
local .env file if present (only the S3/AWS keys, nothing else).

Keys follow the src/jobs.py convention: <S3_PREFIX>/<local repo-relative path>.
Edit MANIFEST below to add/remove inputs.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

# repo-relative local paths to sync; S3 key = <S3_PREFIX>/<this path>
MANIFEST = [
    "models/yolo26l.pt",
    "data/test/test_1.mp4",
    # ReID weights — already MD5-verified locally; pod pulls these from S3 instead of
    # re-downloading from Zenodo (setup_reid_weights.py then just re-verifies the MD5).
    "models/reid/prtreid-soccernet-baseline.pth.tar",
    "models/reid/hrnetv2_w32_imagenet_pretrained.pth",
]

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_env_file() -> None:
    """Populate os.environ with S3/AWS keys from .env if not already set (no dependency)."""
    env_path = _REPO_ROOT / ".env"
    if not env_path.exists():
        return
    wanted = {"S3_BUCKET", "S3_PREFIX", "AWS_REGION", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"}
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k in wanted and not os.getenv(k):
            os.environ[k] = v


def _s3_client():
    try:
        import boto3
    except ImportError:
        print("  boto3 not installed — installing ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "boto3"])
        import boto3
    bucket = os.getenv("S3_BUCKET", "").strip()
    if not bucket:
        raise RuntimeError(
            "S3_BUCKET is empty. Export S3_BUCKET/S3_PREFIX/AWS_REGION + AWS creds, "
            "or put them in .env (this script reads .env for those keys)."
        )
    return boto3.client(
        "s3",
        region_name=os.getenv("AWS_REGION"),
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    ), bucket


def _key_for(rel_path: str) -> str:
    prefix = os.getenv("S3_PREFIX", "").strip("/")
    return f"{prefix}/{rel_path}" if prefix else rel_path


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in ("push", "pull"):
        print(__doc__)
        print("Usage: python scripts/pod_inputs_s3.py [push|pull]")
        sys.exit(2)
    mode = sys.argv[1]

    _load_env_file()
    client, bucket = _s3_client()

    print(f"\n=== pod_inputs_s3.py {mode}  (bucket={bucket}  prefix={os.getenv('S3_PREFIX','')}) ===\n")
    for rel in MANIFEST:
        local = _REPO_ROOT / rel
        key = _key_for(rel)
        if mode == "push":
            if not local.exists():
                print(f"  SKIP (missing locally): {rel}")
                continue
            size_mb = local.stat().st_size / 1e6
            print(f"  push {rel}  ({size_mb:.1f} MB)  ->  s3://{bucket}/{key}")
            client.upload_file(str(local), bucket, key)
        else:  # pull
            local.parent.mkdir(parents=True, exist_ok=True)
            print(f"  pull s3://{bucket}/{key}  ->  {rel}")
            client.download_file(bucket, key, str(local))
            print(f"    done ({local.stat().st_size / 1e6:.1f} MB)")

    print("\n=== complete ===\n")


if __name__ == "__main__":
    main()

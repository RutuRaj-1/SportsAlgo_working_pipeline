#!/usr/bin/env python3
"""
scripts/validation/verify_hashes.py

Audit script to verify cryptographic SHA-256 hashes of critical artifacts
including input video, baseline parquet, tags, and overlay videos.
"""

from pathlib import Path
import hashlib
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_BASE = REPO_ROOT.parent / "experiments"

CHECKS = [
    {
        "name": "Input Video test_video.mp4",
        "path": REPO_ROOT / "test_video.mp4",
        "expected_sha256": "1ebf52fe617a591616f090b355fe745934a1c3eeafdf53edb5be32e0085ac335",
        "required": True
    },
    {
        "name": "Baseline stage_9_final.parquet",
        "path": REPO_ROOT / "output" / "test_run" / "stage_9_final.parquet",
        "expected_sha256": "1305c6775c92185f65d14cbc692bb8ff6bd12401bcb45dc9e6d09b477866bbdf",
        "required": True
    },
    {
        "name": "Branch 3 C3-B stage_9_final.parquet",
        "path": EXP_BASE / "c3-ocsort-relink" / "C3-B_swin6_20261015_002550" / "stage_9_final.parquet",
        "expected_sha256": "972b389106eacd1423ec7209fa0b8d2ab3a1e7c16b93b710205f4b2b54bc64e7",
        "required": True
    },
    {
        "name": "Branch 4 C13 stage_9_final.parquet",
        "path": EXP_BASE / "c13-quality-relink" / "C13_20261015_010446" / "stage_9_final.parquet",
        "expected_sha256": "29df976b4c8db1bc0fb2bfbd3bb0d2c3c5e4c6ec2624a7c4d05add21d1d81857",
        "required": True
    },
    {
        "name": "Branch 4 C13-NoAdapt overlay video (matches C3-B overlay)",
        "path": EXP_BASE / "c13-quality-relink" / "C13-NoAdapt_20261015_010703" / "tracking_overlay.mp4",
        "expected_sha256": "0a18aa607e29abf638e58caaa61994a8b8682414897cfb0c08d75af3089a5f3e",
        "required": False
    }
]

def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("# Artifact Cryptographic Hash Verification\n")
    all_passed = True
    for item in CHECKS:
        p = item["path"]
        name = item["name"]
        expected = item["expected_sha256"]
        required = item["required"]
        
        if not p.exists():
            status = "FAIL (Missing)" if required else "SKIPPED (Optional file not present)"
            if required:
                all_passed = False
            print(f"- {name}: {status} -> {p}")
            continue
            
        actual = compute_sha256(p)
        if actual == expected:
            print(f"- {name}: PASS")
            print(f"  SHA-256: {actual}")
        else:
            print(f"- {name}: MISMATCH")
            print(f"  Expected: {expected}")
            print(f"  Actual:   {actual}")
            if required:
                all_passed = False

    print("\n" + ("=" * 40))
    if all_passed:
        print("ALL VERIFICATIONS PASSED")
        sys.exit(0)
    else:
        print("ONE OR MORE VERIFICATIONS FAILED")
        sys.exit(1)

if __name__ == "__main__":
    main()

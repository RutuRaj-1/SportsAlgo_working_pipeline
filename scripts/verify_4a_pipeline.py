"""
CHECK 4 helper: run stages 6-9 from a given checkpoint dir and report
SHA256 of stage_9_final.parquet.

Usage:
    python scripts/verify_4a_pipeline.py <checkpoint_dir>

Set NEG_GRAPH_ENABLED env before calling to control the flag.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python scripts/verify_4a_pipeline.py <checkpoint_dir>")
        return 1

    ckpt_dir = sys.argv[1]
    os.environ["PIPELINE_CHECKPOINT_DIR"] = ckpt_dir
    neg_enabled = os.environ.get("NEG_GRAPH_ENABLED", "False")
    print(f"[verify_4a] Checkpoint dir : {ckpt_dir}")
    print(f"[verify_4a] NEG_GRAPH_ENABLED: {neg_enabled}")
    print()

    import src.exp_det_track.stage_6_aflink as s6
    import src.exp_det_track.stage_7_backfill as s7
    import src.exp_det_track.stage_8_smooth as s8
    import src.exp_det_track.stage_9_emit as s9

    out6 = s6.run(force_rerun=True)
    print(f"[verify_4a] Stage 6 done: {out6}")

    out7 = s7.run(force_rerun=True)
    print(f"[verify_4a] Stage 7 done: {out7}")

    out8 = s8.run(force_rerun=True)
    print(f"[verify_4a] Stage 8 done: {out8}")

    out9 = s9.run(force_rerun=True)
    print(f"[verify_4a] Stage 9 done: {out9}")

    out9_path = Path(out9)
    sha = sha256_file(out9_path)
    size = out9_path.stat().st_size
    print()
    print(f"[verify_4a] stage_9_final.parquet size : {size} bytes")
    print(f"[verify_4a] stage_9_final.parquet SHA256: {sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

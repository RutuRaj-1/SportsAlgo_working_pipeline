"""Phase 10 preparation: write a benchmark-schema snapshot of one processed job (read-only).

Every value comes from an artifact that already exists (video metadata, Stage 9, tracking_metrics.json, the proposal
run, the render registry, the canonical projection). Anything not recorded is written as NOT_MEASURED; nothing is
estimated. Point it at a scratch copy of a store, never at data/sportsalgo_local for experiments that write.

    python scripts/benchmark_snapshot.py --data-root <store> --match <match_id> [--job <job_id>] [--run <gpr_…>]
        [--wall-clock-seconds N] [--peak-cpu-ram-mb N] [--frontend-json <e2e_results.json>] --out <file.json>

Externally sampled measurements (wall clock of the whole run, peak CPU RAM from an external sampler, frontend timings
from the browser harness) may be attached with the optional flags; they are labelled with their source.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--match", required=True)
    ap.add_argument("--job")
    ap.add_argument("--run")
    ap.add_argument("--wall-clock-seconds", type=float)
    ap.add_argument("--peak-cpu-ram-mb", type=float)
    ap.add_argument("--frontend-json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.environ["SPORTSALGO_DATA_ROOT"] = str(Path(args.data_root).resolve())

    from src.identity.match_analytics import run_diagnostics
    from src.storage.local_store import LocalStorageService

    store = LocalStorageService(Path(args.data_root).resolve())
    snap = run_diagnostics(store, args.match, args.job, proposal_run_id=args.run)
    if args.wall_clock_seconds is not None:
        snap["end_to_end_wall_clock_seconds"] = {"value": args.wall_clock_seconds, "source": "EXTERNAL_TIMER"}
    if args.peak_cpu_ram_mb is not None:
        snap["resources"]["peak_cpu_ram_mb"] = args.peak_cpu_ram_mb
        snap["resources"]["peak_cpu_ram_source"] = "EXTERNAL_SAMPLER"
    if args.frontend_json:
        timings = json.loads(Path(args.frontend_json).read_text(encoding="utf-8")).get("timings") or {}
        snap["frontend_responsiveness"] = {"source": "BROWSER_HARNESS", **timings} if timings else "NOT_MEASURED"
    Path(args.out).write_text(json.dumps(snap, indent=2, default=str), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

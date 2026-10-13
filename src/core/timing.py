from __future__ import annotations

import time
from collections import defaultdict
from typing import Dict, Optional


class StageTimer:
    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled
        self._totals: Dict[str, float] = defaultdict(float)
        self._counts: Dict[str, int] = defaultdict(int)
        self._t0: Optional[float] = None
        self._active: Optional[str] = None

    def start(self, stage: str) -> None:
        if not self.enabled:
            return
        if self._active is not None:
            self.stop()
        self._active = stage
        self._t0 = time.perf_counter()

    def stop(self) -> None:
        if not self.enabled or self._active is None or self._t0 is None:
            return
        elapsed = time.perf_counter() - self._t0
        self._totals[self._active] += elapsed
        self._counts[self._active] += 1
        self._active = None
        self._t0 = None

    def report(self, total_wall: float) -> None:
        if not self.enabled:
            return
        self.stop()
        print("[BENCH] ── stage breakdown ──", flush=True)
        for stage in sorted(self._totals.keys()):
            sec = self._totals[stage]
            cnt = self._counts[stage]
            pct = (sec / total_wall * 100.0) if total_wall > 0 else 0.0
            print(f"[BENCH]   {stage:20s} {sec:8.2f}s  ({pct:5.1f}%)  n={cnt:,}", flush=True)
        accounted = sum(self._totals.values())
        unaccounted = max(0.0, total_wall - accounted)
        print(f"[BENCH]   {'(unaccounted)':20s} {unaccounted:8.2f}s  ({unaccounted / total_wall * 100.0 if total_wall else 0:5.1f}%)", flush=True)
        print(f"[BENCH]   {'TOTAL':20s} {total_wall:8.2f}s", flush=True)

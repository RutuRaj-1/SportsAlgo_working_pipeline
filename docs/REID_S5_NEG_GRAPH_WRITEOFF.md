# §5 Negative-Graph — Stage-5 wiring WRITE-OFF (paused, decision needed)

> **Status: PAUSED. Execution abandoned (owner-directed, 2026-06-25 session 19, Claude Code).**
> The §5 spec instruction to wire the negative graph into the **Stage-5 fwd×bwd merge**
> is technically self-defeating. This document records the conflict, the evidence, the
> options, and the full salvaged primitive (so it can be restored in seconds once the
> consumer decision is made). **No §5 code is in the tree.** §7 (loud-GMC) shipped
> separately and is unaffected.

---

## 1. TL;DR verdict

The negative graph is a **single-ID-namespace identity-exclusion structure**: two confirmed
tracks that are visible at the same time (> `NEG_GRAPH_MIN_OVERLAP` shared frames) are
different players and must not share an identity. That is correct and useful for its
**designed consumers — §3 (in-tracker re-acq, one forward pass) and §4 (AFLink, post-merge
tracklets)**.

It **cannot** be wired into the **Stage-5 forward×backward merge** as §5 instructs, because
Stage-5 merges two *full passes over the same timeline*: a **correct** fwd↔bwd merge pairs two
views of the *same* player that **fully overlap in time**. A temporal co-presence edge would
therefore forbid exactly the merges Stage-5 exists to make. With `NEG_GRAPH_ENABLED=True`,
Stage-5 would prevent ~all real merges, not wrong ones.

---

## 2. What §5 asked for (REID_BUILD_SPEC.md §5 + the session-19 build prompt)

- Build ONE shared mutual-exclusion structure: confirmed tracks overlapping
  `> NEG_GRAPH_MIN_OVERLAP` frames cannot share an identity. Consume as HARD infeasibility
  (cost = ∞), not soft cost.
- **Wire into `stage_5_merge_tracks.py`**: any merge pairing two track_ids that share a
  mutual-exclusion edge is forbidden (cost = ∞ in the Hungarian matrix).
- Build the structure from the **same fwd/bwd pre-merge track data Stage 5 already loads**.
- Config: `NEG_GRAPH_ENABLED` (bool, default False) · `NEG_GRAPH_MIN_OVERLAP` (int, =3 → strictly >3).
- Acceptance: disabled ⇒ byte-identical; enabled ⇒ "no merged track is the union of two
  pre-merge tracks co-existing >3 frames"; prevented merges logged loudly.

---

## 3. The conflict (with code evidence)

**(a) The backward pass is a full independent re-tracking of every detection, not a gap-filler.**
`src/exp_det_track/stage_4_track_backward.py` loads *all* NMS-kept detections and runs the
BoostTracker over the entire frame range in reverse (`all_frame_ids_reversed = range(max_frame, -1, -1)`),
emitting a track row per frame the player is present. IDs are simply offset by `+100_000`.
So a player present in frames 0–100 yields a **forward** track ≈[0,100] **and** a **backward**
track ≈[0,100] — the two tracks **fully temporally overlap**.

**(b) Stage-5 only ACCEPTS merges between heavily-overlapping pairs.**
`stage_5_merge_tracks.py::_build_cost_matrix` computes `mean_iou` over **shared frames** and
requires `overlap_ratio = n_overlap / max_len ≥ MERGE_MIN_OVERLAP_RATIO`; the Hungarian result
is then accepted only if `mean_iou ≥ MERGE_IOU_THRESH`. An accepted (correct) merge therefore
**shares many frames** (far more than 3) at high IoU. `_merge_pair` explicitly handles the
`has_fwd and has_bwd` overlap case ("keep the box with higher confidence").

**(c) Therefore the neg-graph forbids the correct merges.**
The §5 edge rule marks any pair sharing `>3` frames as mutually exclusive. Built over the
fwd+bwd pre-merge tracks and applied to the fwd×bwd Hungarian, it stamps cost=∞ on essentially
**every viable merge candidate**. The literal §5 acceptance — *"no merged track is the union of
two pre-merge tracks co-existing >3 frames"* — is, for Stage-5, equivalent to *"Stage-5 must not
merge anything,"* i.e. it forbids Stage-5's core operation.

**(d) The salvaged primitive confirms the intended (single-namespace) use.**
The bodyreid original (`bodyreid:src/merge_tracks.py::build_negative_graph`, line ~968) runs on
**already-canonicalized, single-namespace tracks** and blocks assigning two temporally-overlapping
*canonical* tracks to the **same player identity** (`NegativeGraph.can_assign_player` /
`can_merge`). It was never applied to a cross-pass merge. The structure is a *player-identity*
exclusion over one ID space.

**(e) The spec itself already places the neg-graph at the single-namespace consumers — every place except the §5 wiring line.**
- §3 BEHAVIOR.4: build/consume co-existence counters in the **single forward pass**.
- §4 ACCEPTANCE: veto AFLink stitches between tracklets co-existing `>NEG_GRAPH_MIN_OVERLAP`
  frames (**post-merge, single namespace**).
- `SESSION_HANDOFF.md` §4 DECISIONS-LOCKED: *"Two appearance injection points only
  (Stage 3/4 cost; AFLink). **Stage-5 merge stays motion-only.**"*

The Stage-5 merge hookup is the lone anomaly, and it is the one that is self-defeating.

---

## 4. Options (for chat / owner to decide)

| # | Option | Effect | Cost / risk |
|---|--------|--------|-------------|
| **A** | **Defer Stage-5 wiring; consume in §4 AFLink (and §3) only — RECOMMENDED** | Stage-5 stays motion-only (matches DECISIONS-LOCKED). The shared primitive feeds §4 (post-merge single namespace — the exact bodyreid analog) and §3 when they land. | None. Aligns with spec §3/§4 + the locked decision. The Stage-5 instruction is simply dropped as a category error. |
| **B** | **Spatial-aware Stage-5 guard** | Wire into Stage-5, but only count co-presence when boxes are spatially **disjoint** (low pairwise IoU across shared frames) = two *different* players present together. | Largely **redundant** — Stage-5 already rejects low-IoU pairs via `MERGE_IOU_THRESH`. Adds a new IoU knob and a second IoU pass. Marginal value. |
| **C** | **Proceed literally** | Temporal co-presence over fwd+bwd → cost=∞ in the Hungarian. | Default-False path is byte-identical (acceptance #1 met), but the **enabled path prevents ~all merges**. Not recommended — defeats Stage-5. |

**Recommendation: A.** The neg-graph's value is entirely at the single-namespace identity
consumers (§3, §4). The Stage-5 fwd×bwd merge is not one of them.

---

## 5. Salvaged primitive — preserved for restoration

The reusable structure was built and unit-tested this session, then removed (per "abandon
execution"). It is **namespace-agnostic and consumer-independent** — restore verbatim when
option A/B is chosen, then wire only the chosen consumer.

### `src/exp_det_track/tracker/neg_graph.py`

```python
# src/exp_det_track/tracker/neg_graph.py
"""
Negative graph — ONE shared mutual-exclusion structure for identity assignment.

Two confirmed tracks that co-exist (share more than ``min_overlap`` frames)
cannot be the same identity. Consumers treat an edge as a HARD infeasibility
(cost = inf). Intended consumers: §3 in-tracker re-acq (single forward pass)
and §4 AFLink stitch (post-merge tracklet namespace). NOT for the Stage-5
fwd×bwd merge — see docs/REID_S5_NEG_GRAPH_WRITEOFF.md.
"""
from __future__ import annotations

from typing import Dict, FrozenSet, Iterable, List, Mapping, Set, Tuple


class NegativeGraph:
    """A set of unordered track-id pairs that cannot share an identity."""

    def __init__(self) -> None:
        self._cannot_be_same: Set[FrozenSet[int]] = set()

    def add_exclusion(self, a: int, b: int) -> None:
        if a == b:
            return
        self._cannot_be_same.add(frozenset((int(a), int(b))))

    def is_mutually_exclusive(self, a: int, b: int) -> bool:
        return frozenset((int(a), int(b))) in self._cannot_be_same

    def to_pairs(self) -> List[Tuple[int, int]]:
        return sorted(tuple(sorted(p)) for p in self._cannot_be_same)

    @classmethod
    def from_pairs(cls, pairs: Iterable[Tuple[int, int]]) -> "NegativeGraph":
        g = cls()
        for a, b in pairs:
            g.add_exclusion(a, b)
        return g

    def __len__(self) -> int:
        return len(self._cannot_be_same)


def build_negative_graph(
    track_frames: Mapping[int, Iterable[int]],
    min_overlap: int,
) -> NegativeGraph:
    """Edge when ``|frames_a ∩ frames_b| > min_overlap`` (single namespace)."""
    frame_sets: Dict[int, Set[int]] = {
        int(tid): set(int(f) for f in frames) for tid, frames in track_frames.items()
    }
    graph = NegativeGraph()
    tids = sorted(frame_sets.keys())
    for i in range(len(tids)):
        a = tids[i]
        fa = frame_sets[a]
        if not fa:
            continue
        for j in range(i + 1, len(tids)):
            b = tids[j]
            if len(fa & frame_sets[b]) > min_overlap:
                graph.add_exclusion(a, b)
    return graph
```

### Unit-test case (passed: edges = `[(1,2),(2,4)]`)

`min_overlap=3` (strictly >3 shared frames):

| track | frames | vs 1 | vs 2 | edge? |
|---|---|---|---|---|
| 1 | 0..9 | — | shares {5..9}=5 | 1–2 ✓ |
| 2 | 5..14 | 5 | — | |
| 3 | 100..103 | 0 | 0 | none |
| 4 | 8..11 | {8,9}=2 (not >3) | {8,9,10,11}=4 | 2–4 ✓, 1–4 ✗ |

Plus: order-independence (`is_mutually_exclusive(2,1)==is_mutually_exclusive(1,2)`),
self-pair never excluded, and `from_pairs(to_pairs())` round-trip.

### Config keys (not yet added to `config.py`; add when wiring the chosen consumer)
- `NEG_GRAPH_ENABLED` (bool, default False)
- `NEG_GRAPH_MIN_OVERLAP` (int, default 3 → strictly >3 shared frames)

---

## 6. Owner action required

Pick option **A / B / C** in §4. On A or B, restore `neg_graph.py` from §5 above, add the two
config keys, and wire only the chosen consumer (A: §4 AFLink `score_pair` veto when it is built;
B: a spatial-aware guard inside Stage-5). Until then, the negative graph is **not built and not
consumed** anywhere in the pipeline.

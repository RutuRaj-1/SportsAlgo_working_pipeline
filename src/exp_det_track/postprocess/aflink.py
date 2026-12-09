# src/exp_det_track/postprocess/aflink.py
"""
Heuristic AFLink — Offline Tracklet Association (train-free).

Adapted from StrongSORT's AFLink module:
  https://github.com/dyhBUPT/StrongSORT  (MIT License)

This version replaces the trained MLP with a purely geometric scoring function.
The interface is pluggable: swap `score_pair()` for a model-based scorer later
without changing the orchestration logic.

Algorithm overview:
  1. Build per-tracklet summary (end-frame centroid, start-frame centroid, areas).
  2. Enumerate all ordered candidate pairs (A ends before B starts) that pass
     the three pre-filters:
       a. Temporal gap : 0 < (B.start − A.end) <= AFLINK_MAX_GAP_FRAMES
       b. Spatial dist : euclidean(A.last_centroid, B.first_centroid) <= AFLINK_MAX_DIST_PX
       c. Size ratio   : 0.5 <= (A.last_area / B.first_area) <= 2.0
  3. Score each candidate:
       spatial_proximity  = 1 − dist / AFLINK_MAX_DIST_PX
       temporal_proximity = 1 − gap  / AFLINK_MAX_GAP_FRAMES
       size_consistency   = 1 − |area_A − area_B| / max(area_A, area_B)
       score = (spatial_proximity + temporal_proximity + size_consistency) / 3
  4. Accept pairs where score >= AFLINK_SCORE_THRESH.
  5. Greedy assignment: sort by score descending, accept each pair only if
     neither tracklet's tail (A) or head (B) is already claimed.
  6. Merge accepted chains: lower track_id wins, rows are re-labelled.
  7. Return merged DataFrame with same schema as input.

Camera panning note:
  Spatial distances are computed on raw pixel coordinates.  Camera panning will
  shift all player positions between frames.  For a 30-frame gap at 25 fps (1.2 s),
  a hard pan of ~300 px is plausible.  AFLINK_MAX_DIST_PX=100 is deliberately
  conservative for a static or slow-pan camera.  For a high-pan match, raise
  AFLINK_MAX_DIST_PX in config.  The temporal gap filter (≤30 frames) bounds the
  worst-case panning artefact to a manageable window.

Public API:
  run_aflink(
      df          : pd.DataFrame,
      max_gap     : int,
      max_dist_px : float,
      score_thresh: float,
  ) -> pd.DataFrame
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from src.exp_det_track.tracker.neg_graph import NegativeGraph, build_negative_graph
from src.exp_det_track.postprocess.reid_appearance import (
    TrackAppearance, mean_cosine, masked_mean_cosine,
    masked_cosine_with_unmasked_fallback,
)
# mean_cosine = UNMASKED equal-weight mean over all K parts (visibility ignored) — the Lever-1 Part-A
# fallback metric used ONLY when masked_mean_cosine abstains (NaN) and the fallback is enabled.

# Pluggable arm-E pairwise-similarity function (X3 may swap the metric later without a signature change).
AppSimFn = Callable[[TrackAppearance, TrackAppearance], float]

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Per-tracklet summary — computed once, used in all candidate checks
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrackletSummary:
    """Precomputed boundary descriptors for one tracklet.

    Attributes:
        track_id   : Unique track identifier (int).
        start_frame: First frame_id in the tracklet.
        end_frame  : Last frame_id in the tracklet.
        first_cx   : Centroid-x of the first (earliest) bounding box.
        first_cy   : Centroid-y of the first (earliest) bounding box.
        last_cx    : Centroid-x of the last (latest) bounding box.
        last_cy    : Centroid-y of the last (latest) bounding box.
        first_area : Area (w*h) of the first bounding box.
        last_area  : Area (w*h) of the last bounding box.
    """
    track_id:    int
    start_frame: int
    end_frame:   int
    first_cx:    float
    first_cy:    float
    last_cx:     float
    last_cy:     float
    first_area:  float
    last_area:   float


def _build_summaries(df: pd.DataFrame) -> List[TrackletSummary]:
    """Build TrackletSummary for every unique track_id in *df*.

    Groups the DataFrame by track_id, then extracts boundary descriptors
    from the earliest and latest row in each group.

    Args:
        df: Input DataFrame with columns
            {frame_id, track_id, x1, y1, x2, y2, conf, box_source}.

    Returns:
        List of TrackletSummary, one per track_id, unsorted.
    """
    summaries: List[TrackletSummary] = []

    for tid, grp in df.groupby("track_id"):
        # Sort by frame_id to get true first/last boxes
        grp_sorted = grp.sort_values("frame_id")
        first_row = grp_sorted.iloc[0]
        last_row  = grp_sorted.iloc[-1]

        # Compute centroid and area from xyxy bounding boxes
        def _cx_cy_area(row) -> Tuple[float, float, float]:
            """Return (cx, cy, area) from a row with x1, y1, x2, y2."""
            cx   = (float(row.x1) + float(row.x2)) / 2.0
            cy   = (float(row.y1) + float(row.y2)) / 2.0
            area = max(0.0, float(row.x2) - float(row.x1)) * \
                   max(0.0, float(row.y2) - float(row.y1))
            return cx, cy, area

        f_cx, f_cy, f_area = _cx_cy_area(first_row)
        l_cx, l_cy, l_area = _cx_cy_area(last_row)

        summaries.append(TrackletSummary(
            track_id    = int(tid),
            start_frame = int(grp_sorted["frame_id"].min()),
            end_frame   = int(grp_sorted["frame_id"].max()),
            first_cx    = f_cx,
            first_cy    = f_cy,
            last_cx     = l_cx,
            last_cy     = l_cy,
            first_area  = f_area,
            last_area   = l_area,
        ))

    return summaries


# ---------------------------------------------------------------------------
# Candidate generation & scoring (heuristic, train-free)
# ---------------------------------------------------------------------------

def _euclidean(cx1: float, cy1: float, cx2: float, cy2: float) -> float:
    """Euclidean distance between two 2-D centroid coordinates."""
    return float(np.sqrt((cx2 - cx1) ** 2 + (cy2 - cy1) ** 2))


def score_pair(
    a: TrackletSummary,
    b: TrackletSummary,
    max_gap: int,
    max_dist_px: float,
) -> Optional[float]:
    """Compute the heuristic AFLink score for the ordered pair (A → B).

    Assumes A ends before B starts (enforced by caller via temporal gap check).

    Scoring formula (equal weights):
        spatial_proximity  = 1 − dist / max_dist_px
        temporal_proximity = 1 − gap  / max_gap
        size_consistency   = 1 − |area_A_last − area_B_first| /
                                  max(area_A_last, area_B_first)
        score = (spatial_proximity + temporal_proximity + size_consistency) / 3

    Pre-filters (returns None if any fails):
        1. Temporal gap    : 0 < gap <= max_gap
        2. Spatial distance: dist    <= max_dist_px
        3. Size ratio      : 0.5    <= area_A / area_B <= 2.0

    Args:
        a          : Summary of the "tail" tracklet (ends first).
        b          : Summary of the "head" tracklet (starts later).
        max_gap    : Maximum allowed temporal gap in frames.
        max_dist_px: Maximum allowed centroid-to-centroid Euclidean distance.

    Returns:
        Heuristic score in [0, 1], or None if any pre-filter fails.
    """
    # --- Pre-filter 1: temporal gap ---
    # gap is the number of frames strictly between A's last frame and B's first frame
    gap = b.start_frame - a.end_frame
    if gap <= 0 or gap > max_gap:
        return None

    # --- Pre-filter 2: spatial distance (A's last centroid -> B's first centroid) ---
    dist = _euclidean(a.last_cx, a.last_cy, b.first_cx, b.first_cy)
    if dist > max_dist_px:
        return None

    # --- Pre-filter 3: size ratio (both areas must be > 0) ---
    area_a = a.last_area
    area_b = b.first_area
    if area_a <= 0.0 or area_b <= 0.0:
        return None  # degenerate box — skip
    ratio = area_a / area_b
    if ratio < 0.5 or ratio > 2.0:
        return None

    # --- Scoring ---
    # All three sub-scores are in [0, 1]; averaged with equal weights
    spatial_proximity  = 1.0 - (dist / max_dist_px)
    temporal_proximity = 1.0 - (gap  / max_gap)
    # Size consistency: how close the two box areas are in relative terms
    size_consistency   = 1.0 - abs(area_a - area_b) / max(area_a, area_b)

    return (spatial_proximity + temporal_proximity + size_consistency) / 3.0


def _find_candidates(
    summaries: List[TrackletSummary],
    max_gap: int,
    max_dist_px: float,
    score_thresh: float,
    neg_graph: Optional[NegativeGraph] = None,
    track_app: Optional[Dict[int, TrackAppearance]] = None,
    app_floor: Optional[float] = None,
    unmasked_fallback: bool = False,
    unmasked_floor: Optional[float] = None,
    geom_require_app: bool = False,
) -> Tuple[List[Tuple[float, int, int]], List[Tuple[int, int]], List[Tuple[int, int, float]], List[Tuple[int, int]]]:
    """Enumerate all valid (A → B) pairs and return scored candidates.

    Iterates over all ordered pairs where A ends before B starts.
    Applies the negative-graph veto (§4a) then the §4b appearance floor-gate,
    both AFTER `score_pair()` so they only touch genuinely motion-plausible pairs.

    Args:
        summaries   : One TrackletSummary per track.
        max_gap     : Max temporal gap for a link candidate.
        max_dist_px : Max spatial distance for a link candidate.
        score_thresh: Min score to include a pair in output.
        neg_graph   : Mutual-exclusion structure (§5). If not None, any pair
                      whose two track_ids are mutually exclusive is vetoed
                      before scoring. None ⇒ no veto (byte-identical behaviour).
        track_app   : §4b — {track_id: arm-E TrackAppearance}. If not None, the
                      appearance consumer is active: (1) FLOOR-GATE — a pair whose
                      arm-E cosine < app_floor is vetoed (appearance says different
                      player); (2) RANKING TIEBREAKER — the arm-E cosine is a strict
                      SECONDARY sort key, so it only reorders pairs with an EXACTLY
                      equal geometric score (never overrides a confident motion
                      match). Pairs missing an embedding on either side ABSTAIN
                      (motion-only). None ⇒ appearance off (byte-identical).
        app_floor   : Absolute arm-E cosine floor (REID_APP_SIM_FLOOR). Required
                      when track_app is not None.

    Returns:
        (candidates, vetoed_pairs, app_vetoed) where candidates is the list of
        (score, tail_track_id, head_track_id) tuples sorted best-first, vetoed_pairs
        is the neg-graph-suppressed (tail, head) pairs, and app_vetoed is the
        appearance-floor-suppressed (tail, head, cosine) triples.
    """
    # Sort summaries by end_frame to enable early-exit on temporal gap
    sorted_by_end = sorted(summaries, key=lambda s: s.end_frame)

    # (geom_score, app_sort_key, tail_id, head_id); app_sort_key is the strict
    # secondary key (arm-E cosine, or -inf when appearance abstains / is off).
    scored: List[Tuple[float, float, int, int]] = []
    vetoed_pairs: List[Tuple[int, int]] = []
    app_vetoed: List[Tuple[int, int, float]] = []
    geom_refused: List[Tuple[int, int]] = []  # Lever-2: refused (no descriptor either side)
    n = len(sorted_by_end)

    for i, a in enumerate(sorted_by_end):
        for j in range(i + 1, n):
            b = sorted_by_end[j]

            # Early exit: if B ends before or at A's end, it can't be a head
            # (B's start could still be <= A's end — handled in score_pair)
            # Early exit on temporal gap to avoid O(n^2) full scan when n is large
            if b.start_frame - a.end_frame > max_gap:
                # All subsequent B's start even later — stop inner loop
                # NOTE: sorted_by_end is sorted by END frame, not start frame,
                # so we cannot short-circuit based on start_frame here.
                # We can only short-circuit when we know ALL remaining B's have
                # start > a.end + max_gap, which is not guaranteed.
                # So we do NOT break here; we continue and let score_pair filter.
                pass

            sc = score_pair(a, b, max_gap, max_dist_px)
            if sc is None or sc < score_thresh:
                continue  # not a stitch candidate regardless of the neg-graph

            # --- §4a negative-graph veto ---
            # Applied only to pairs that ALREADY pass geometric feasibility, so
            # n_vetoed counts genuinely PREVENTED stitches (not every enumerated
            # co-present pair, most of which the gap filter rejects anyway). Two
            # tracklets co-existing > NEG_GRAPH_MIN_OVERLAP frames cannot be the
            # same identity → suppress + loud-log.
            if neg_graph is not None and neg_graph.is_mutually_exclusive(
                a.track_id, b.track_id
            ):
                vetoed_pairs.append((a.track_id, b.track_id))
                log.warning(
                    "[AFLink][NEG-GRAPH VETO] Refusing stitch %d --> %d "
                    "(mutually exclusive: co-present tracklets).",
                    a.track_id, b.track_id,
                )
                continue

            # --- §4b appearance floor-gate + ranking tiebreaker (motion stays dominant) ---
            # Appearance can only VETO a geometry-plausible stitch (below floor ⇒
            # different player) or break an EXACT geometric tie — it NEVER forces a
            # stitch and NEVER overrides a confident (higher-geom-score) motion match.
            app_key = float("-inf")
            if track_app is not None:
                aa = track_app.get(a.track_id)
                ab = track_app.get(b.track_id)
                # SHARED fallback helper (single source with the §3 in-track veto): masked vis-weighted
                # cosine (swin6 in-domain vis head, Part C.2), falling back to the unmasked mean when the
                # masked metric abstains (NaN: 0 jointly-visible parts) but both descriptors exist.
                app_cos, app_mode = masked_cosine_with_unmasked_fallback(aa, ab)
                if app_mode == "masked":
                    if app_cos < app_floor:
                        app_vetoed.append((a.track_id, b.track_id, app_cos))
                        log.warning(
                            "[AFLink][APP FLOOR-GATE] REJECT stitch %d --> %d "
                            "(arm-E cos=%.4f < floor=%.4f: appearance says different "
                            "player; treat as new player). geom_score=%.3f",
                            a.track_id, b.track_id, app_cos, app_floor, sc,
                        )
                        continue
                    app_key = app_cos
                    log.info(
                        "[AFLink][APP] eligible stitch %d --> %d "
                        "(arm-E cos=%.4f >= floor=%.4f, geom_score=%.3f).",
                        a.track_id, b.track_id, app_cos, app_floor, sc,
                    )
                elif app_mode == "unmasked" and unmasked_fallback:
                    # --- Lever 1 Part A: masked metric ABSTAINED (0 jointly-visible parts) but BOTH
                    # descriptors exist -> fall back to the UNMASKED cosine so the veto can still fire
                    # instead of ceding to geometry (root cause of the (16,35)-class bad merges).
                    if app_cos < unmasked_floor:
                        app_vetoed.append((a.track_id, b.track_id, app_cos))
                        log.warning(
                            "[AFLink][APP UNMASKED-FALLBACK] REJECT stitch %d --> %d "
                            "(masked abstained; unmasked cos=%.4f < unmasked_floor=%.4f: "
                            "different player). geom_score=%.3f",
                            a.track_id, b.track_id, app_cos, unmasked_floor, sc,
                        )
                        continue
                    log.info(
                        "[AFLink][APP UNMASKED-FALLBACK] PASS stitch %d --> %d "
                        "(masked abstained; unmasked cos=%.4f >= unmasked_floor=%.4f; "
                        "motion-only ranking). geom_score=%.3f",
                        a.track_id, b.track_id, app_cos, unmasked_floor, sc,
                    )
                else:
                    # abstain: no descriptor either side, OR masked-NaN with the fallback OFF.
                    # --- Lever 2: refuse the blind geometric merge when appearance cannot confirm ---
                    if geom_require_app:
                        geom_refused.append((a.track_id, b.track_id))
                        log.warning(
                            "[AFLink][GEOM-REQUIRE-APP] REFUSE stitch %d --> %d "
                            "(appearance TOTALLY ABSTAINS — no descriptor on one/both sides; "
                            "refusing blind geometric merge). geom_score=%.3f",
                            a.track_id, b.track_id, sc,
                        )
                        continue
                    log.info(
                        "[AFLink][APP] ABSTAIN stitch %d --> %d "
                        "(no valid arm-E embedding on one side; motion-only). "
                        "geom_score=%.3f",
                        a.track_id, b.track_id, sc,
                    )

            scored.append((sc, app_key, a.track_id, b.track_id))

    # Primary key = geometric score (motion dominant); secondary = arm-E cosine
    # (tiebreaker only). Both descending ⇒ best links accepted first in greedy pass.
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    candidates: List[Tuple[float, int, int]] = [(g, t, h) for g, _k, t, h in scored]

    log.debug(
        "[AFLink] Candidate pairs found: %d (score_thresh=%.2f)",
        len(candidates), score_thresh,
    )

    return candidates, vetoed_pairs, app_vetoed, geom_refused


def _greedy_assign_safe(
    candidates: List[Tuple[float, int, int]],
    track_frames: Dict[int, Set[int]],
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int, str]]]:
    """
    Greedy one-to-one assignment enforcing zero duplicate (track_id, frame_id) collisions
    across merged chains/components. Conflicting pairs are rejected cleanly and preserved
    in rejected_conflicts rather than dropping detection rows.
    """
    claimed_tails: Set[int] = set()
    claimed_heads: Set[int] = set()
    accepted: List[Tuple[int, int]] = []
    rejected_conflicts: List[Tuple[int, int, str]] = []

    parent: Dict[int, int] = {tid: tid for tid in track_frames}
    cluster_frames: Dict[int, Set[int]] = {tid: set(fs) for tid, fs in track_frames.items()}

    def _find(x: int) -> int:
        if x not in parent:
            parent[x] = x
            cluster_frames[x] = set()
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _score, tail_id, head_id in candidates:
        if tail_id in claimed_tails or head_id in claimed_heads:
            continue
        ra = _find(tail_id)
        rb = _find(head_id)
        if ra != rb and (cluster_frames[ra] & cluster_frames[rb]):
            rejected_conflicts.append((tail_id, head_id, "DUPLICATE_TRACK_FRAME_CONFLICT"))
            log.warning(
                "[AFLink][CONFLICT] Rejected stitch %d --> %d: DUPLICATE_TRACK_FRAME_CONFLICT "
                "(combined cluster shares overlapping frame_id).",
                tail_id, head_id,
            )
            continue
        accepted.append((tail_id, head_id))
        claimed_tails.add(tail_id)
        claimed_heads.add(head_id)
        if ra != rb:
            parent[rb] = ra
            cluster_frames[ra] |= cluster_frames[rb]

    return accepted, rejected_conflicts


# ---------------------------------------------------------------------------
# Greedy assignment: each tracklet's tail and head can be claimed once
# ---------------------------------------------------------------------------

def _greedy_assign(
    candidates: List[Tuple[float, int, int]],
) -> List[Tuple[int, int]]:
    """Greedy one-to-one assignment of (A → B) link pairs.

    Processes candidates in score-descending order.  A pair is accepted only
    if A's tail and B's head are both unclaimed.

    Each tracklet participates in at most ONE link:
      - As a tail  (A provides the ending; already claimed as tail → skip)
      - As a head  (B provides the starting; already claimed as head → skip)

    This does NOT prevent a tracklet from being both B in one link and A in
    another (chain linking: X → Y → Z).  That is handled in `_merge_chains()`.

    Args:
        candidates: List of (score, tail_id, head_id) sorted descending.

    Returns:
        List of accepted (tail_id, head_id) pairs.
    """
    claimed_tails: Set[int] = set()   # track_ids already used as a tail (A)
    claimed_heads: Set[int] = set()   # track_ids already used as a head (B)
    accepted: List[Tuple[int, int]] = []

    for _score, tail_id, head_id in candidates:
        # Both sides must be unclaimed
        if tail_id in claimed_tails:
            continue
        if head_id in claimed_heads:
            continue

        # Accept this link
        accepted.append((tail_id, head_id))
        claimed_tails.add(tail_id)
        claimed_heads.add(head_id)

    log.debug("[AFLink] Greedy assignment accepted %d pairs.", len(accepted))
    return accepted


# ---------------------------------------------------------------------------
# Chain resolution: flatten (A→B), (B→C) chains into one canonical ID
# ---------------------------------------------------------------------------

def _resolve_chains(
    accepted_pairs: List[Tuple[int, int]],
    all_track_ids: Set[int],
) -> Dict[int, int]:
    """Resolve multi-hop chains into a canonical ID mapping.

    Given pairs [(A→B), (B→C), (D→E)], produces:
        {A: A, B: A, C: A, D: D, E: D}
    (lower track_id wins within each chain).

    Unmapped track_ids (singletons) map to themselves.

    Algorithm:
      1. Build adjacency: next[tail] = head
      2. Walk chains: follow next[] until no successor
      3. Within each chain, canonical = min(track_id in chain)
      4. All IDs in chain → canonical

    Args:
        accepted_pairs : List of (tail_id, head_id) accepted links.
        all_track_ids  : Set of every track_id in the input DataFrame
                         (needed to add singletons to the output map).

    Returns:
        Dict mapping every original track_id to its canonical track_id.
    """
    # Build a successor map: tail → head (each tail appears at most once)
    successor: Dict[int, int] = {tail: head for tail, head in accepted_pairs}
    # Build a predecessor map to find chain starts
    has_predecessor: Set[int] = {head for _, head in accepted_pairs}

    # Chain starts: track_ids that are tails but NOT heads of any link
    chain_starts = [tail for tail, _ in accepted_pairs if tail not in has_predecessor]

    id_map: Dict[int, int] = {}

    for start in chain_starts:
        # Walk the chain from start
        chain: List[int] = [start]
        current = start
        while current in successor:
            current = successor[current]
            chain.append(current)

        # Canonical ID = minimum track_id in the chain (lower wins)
        canonical = min(chain)
        for tid in chain:
            id_map[tid] = canonical

    # Singletons: track_ids that appear in neither tail nor head
    for tid in all_track_ids:
        if tid not in id_map:
            id_map[tid] = tid  # maps to itself

    return id_map


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_aflink(
    df: pd.DataFrame,
    max_gap: int,
    max_dist_px: float,
    score_thresh: float,
    neg_graph_enabled: bool = False,
    neg_graph_min_overlap: int = 3,
    app_enabled: bool = False,
    track_app: Optional[Dict[int, TrackAppearance]] = None,
    app_floor: Optional[float] = None,
    unmasked_fallback: bool = False,
    unmasked_floor: Optional[float] = None,
    geom_require_app: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Run heuristic AFLink offline stitching on a merged tracks DataFrame.

    This is the main entry point called by stage_6_aflink.py.

    Args:
        df          : Input DataFrame — must have columns:
                        {frame_id, track_id, x1, y1, x2, y2, conf, box_source}
        max_gap     : Max temporal gap in frames (AFLINK_MAX_GAP_FRAMES).
        max_dist_px : Max centroid-to-centroid distance in pixels (AFLINK_MAX_DIST_PX).
        score_thresh: Min score to accept a link (AFLINK_SCORE_THRESH).
        neg_graph_enabled    : §4a — if True, build a NegativeGraph from the
                        (pre-relabel) track_id→frames table and veto any stitch
                        between mutually-exclusive tracklets. Default False ⇒
                        byte-identical to pre-§4a behaviour.
        neg_graph_min_overlap: Co-presence threshold (NEG_GRAPH_MIN_OVERLAP);
                        edge when two tracklets share strictly more than this
                        many frames. Only consulted when neg_graph_enabled.
        app_enabled : §4b — if True (and track_app provided), the arm-E appearance
                        consumer is active: floor-gate veto + ranking tiebreaker.
                        Default False ⇒ byte-identical to pre-§4b behaviour.
        track_app   : {track_id: arm-E TrackAppearance}, one descriptor per track,
                        built by the caller from the Stage-2b embeddings. Required
                        when app_enabled.
        app_floor   : Absolute arm-E cosine floor (REID_APP_SIM_FLOOR). Required
                        when app_enabled.

    Returns:
        (stitched_df, stats_dict) where:
          stitched_df — same schema as df, with track_ids remapped.
          stats_dict  — diagnostic counters:
            {
              "n_tracks_before": int,
              "n_candidates"   : int,
              "n_accepted"     : int,
              "n_tracks_after" : int,
              "n_vetoed"       : int,
            }

    Raises:
        ValueError: If required columns are missing from df.
        RuntimeError: If stitching produces 0 output rows.
    """
    # --- Validate input columns ---
    required_cols = {"frame_id", "track_id", "x1", "y1", "x2", "y2", "conf", "box_source"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"[AFLink] Input DataFrame missing required columns: {missing}. "
            f"Found: {list(df.columns)}"
        )

    n_tracks_before = df["track_id"].nunique()
    all_track_ids   = set(df["track_id"].unique().tolist())

    log.info(
        "[AFLink] Input: %d rows, %d unique tracks",
        len(df), n_tracks_before,
    )
    log.info(
        "[AFLink] Params: max_gap=%d  max_dist_px=%.1f  score_thresh=%.2f",
        max_gap, max_dist_px, score_thresh,
    )

    # --- §4a: Build the negative graph ONCE, from the pre-relabel table ---
    # track_id → {frame_id} grouped on the Stage-6 input (= Stage-5 output),
    # BEFORE any AFLink relabeling. Default-off ⇒ neg_graph stays None (no-op).
    neg_graph: Optional[NegativeGraph] = None
    if neg_graph_enabled:
        track_frames: Dict[int, Set[int]] = {
            int(tid): set(int(f) for f in grp["frame_id"].tolist())
            for tid, grp in df.groupby("track_id")
        }
        neg_graph = build_negative_graph(track_frames, neg_graph_min_overlap)
        log.info(
            "[AFLink] NEG_GRAPH_ENABLED=true: built negative graph "
            "(%d mutual-exclusion edges, min_overlap=%d) from %d tracks.",
            len(neg_graph), neg_graph_min_overlap, n_tracks_before,
        )

    # --- §4b: resolve the appearance consumer (default-off ⇒ no-op) ---
    # Active only when the caller both enables it AND supplies per-track descriptors.
    _track_app: Optional[Dict[int, TrackAppearance]] = None
    if app_enabled:
        if track_app is None:
            raise ValueError(
                "[AFLink] app_enabled=True but track_app is None. The caller must "
                "build per-track arm-E descriptors before enabling the §4b consumer."
            )
        if app_floor is None:
            raise ValueError(
                "[AFLink] app_enabled=True but app_floor is None. Pass "
                "REID_APP_SIM_FLOOR (derived, config)."
            )
        _track_app = track_app
        log.info(
            "[AFLink] REID_APP_CONSUMER_ENABLED=true (§4b): arm-E floor-gate + ranking "
            "tiebreaker active. app_floor=%.4f, tracks_with_app=%d/%d.",
            app_floor, len(track_app), n_tracks_before,
        )

    # --- Step 1: Build per-tracklet summaries & frame-collision index ---
    summaries = _build_summaries(df)
    summary_by_id: Dict[int, TrackletSummary] = {s.track_id: s for s in summaries}
    track_frames_map: Dict[int, Set[int]] = {
        int(tid): set(int(f) for f in grp["frame_id"].tolist())
        for tid, grp in df.groupby("track_id")
    }

    # --- Step 2: Find and score candidates (neg-graph + §4b appearance applied here) ---
    candidates, vetoed_pairs, app_vetoed, geom_refused = _find_candidates(
        summaries, max_gap, max_dist_px, score_thresh, neg_graph=neg_graph,
        track_app=_track_app, app_floor=app_floor,
        unmasked_fallback=unmasked_fallback, unmasked_floor=unmasked_floor,
        geom_require_app=geom_require_app,
    )
    cand_score_map: Dict[Tuple[int, int], float] = {(t, h): float(sc) for sc, t, h in candidates}
    n_candidates = len(candidates)
    n_vetoed = len(vetoed_pairs)
    n_app_vetoed = len(app_vetoed)
    n_geom_refused = len(geom_refused)

    if neg_graph_enabled:
        # Loud summary of the veto outcome (per the loud-failure rule).
        log.warning(
            "[AFLink][NEG-GRAPH VETO] %d stitch candidate(s) vetoed by the "
            "negative graph: %s",
            n_vetoed, sorted(vetoed_pairs),
        )

    if app_enabled:
        # Loud summary of the appearance floor-gate outcome.
        log.warning(
            "[AFLink][APP FLOOR-GATE] %d stitch candidate(s) rejected below arm-E "
            "floor=%.4f: %s",
            n_app_vetoed, app_floor,
            sorted((t, h, round(c, 4)) for t, h, c in app_vetoed),
        )

    if n_geom_refused > 0:
        # Lever-2: loud summary of the geometric-merge appearance-gating outcome.
        log.warning(
            "[AFLink][GEOM-REQUIRE-APP] %d stitch candidate(s) REFUSED (no descriptor "
            "on one/both sides — appearance totally abstained): %s",
            n_geom_refused, sorted(geom_refused),
        )

    log.info(
        "[AFLink] Candidate pairs passing all filters: %d",
        n_candidates,
    )

    # --- Step 3: Conflict-safe greedy one-to-one assignment ---
    accepted_pairs, conflict_rejected = _greedy_assign_safe(candidates, track_frames_map)
    n_accepted = len(accepted_pairs)

    log.info(
        "[AFLink] Accepted link pairs (greedy): %d",
        n_accepted,
    )

    # Log each accepted link for debugging
    for tail_id, head_id in accepted_pairs:
        log.info(
            "[AFLink] Link: track %d --> track %d",
            tail_id, head_id,
        )

    # --- Step 4: Resolve chains to canonical IDs ---
    id_map = _resolve_chains(accepted_pairs, all_track_ids)

    # Log canonical groups (chains with > 1 member)
    canonical_to_members: Dict[int, List[int]] = {}
    for orig_id, canon_id in id_map.items():
        canonical_to_members.setdefault(canon_id, []).append(orig_id)
    for canon_id, members in sorted(canonical_to_members.items()):
        if len(members) > 1:
            log.info(
                "[AFLink] Chain merged into track_id=%d: %s",
                canon_id, sorted(members),
            )

    # --- Step 5: Remap track_ids in DataFrame ---
    # Vectorised remap via pandas map() — no Python loop over rows
    stitched_df = df.copy()
    stitched_df["track_id"] = stitched_df["track_id"].map(id_map)

    # Sanity: no NaN track_ids (all original IDs must be in id_map)
    nan_track_ids = stitched_df["track_id"].isna().sum()
    if nan_track_ids > 0:
        raise RuntimeError(
            f"[AFLink] CRITICAL: {nan_track_ids} rows have NaN track_id after remap. "
            "This indicates a bug in _resolve_chains() — some IDs were not mapped."
        )

    # Cast back to int64 (map() may upcast to float if there were any NaNs)
    stitched_df["track_id"] = stitched_df["track_id"].astype("int64")

    # --- Step 6: Sort output for deterministic Parquet layout ---
    stitched_df = stitched_df.sort_values(
        ["track_id", "frame_id"]
    ).reset_index(drop=True)

    n_tracks_after = stitched_df["track_id"].nunique()

    if len(stitched_df) == 0:
        raise RuntimeError(
            "[AFLink] Stitching produced 0 output rows. Input DataFrame was non-empty; "
            "this indicates a critical bug in the remap logic."
        )

    def _pair_metrics(t_id: int, h_id: int) -> Tuple[Optional[int], Optional[float], Optional[float], Optional[str]]:
        sa = summary_by_id.get(t_id)
        sb = summary_by_id.get(h_id)
        gap_v = int(sb.start_frame - sa.end_frame) if (sa and sb) else None
        dist_v = round(_euclidean(sa.last_cx, sa.last_cy, sb.first_cx, sb.first_cy), 2) if (sa and sb) else None
        app_sim = None
        app_m = None
        if _track_app is not None:
            cos_v, m_v = masked_cosine_with_unmasked_fallback(_track_app.get(t_id), _track_app.get(h_id))
            app_m = m_v
            app_sim = round(float(cos_v), 4) if np.isfinite(cos_v) else None
        return gap_v, dist_v, app_sim, app_m

    aflink_accepted_details: List[Dict[str, Any]] = []
    for t_id, h_id in accepted_pairs:
        gap_v, dist_v, app_sim, app_m = _pair_metrics(t_id, h_id)
        aflink_accepted_details.append({
            "tail_id": int(t_id),
            "head_id": int(h_id),
            "method": "aflink_geometric",
            "accepted": True,
            "gap_frames": gap_v,
            "spatial_dist_px": dist_v,
            "geom_score": round(cand_score_map.get((t_id, h_id), 0.0), 4),
            "app_similarity": app_sim,
            "app_mode": app_m,
        })

    aflink_rejected_details: List[Dict[str, Any]] = []
    for t_id, h_id in vetoed_pairs:
        gap_v, dist_v, app_sim, app_m = _pair_metrics(t_id, h_id)
        aflink_rejected_details.append({
            "tail_id": int(t_id), "head_id": int(h_id), "method": "aflink_geometric",
            "accepted": False, "gap_frames": gap_v, "spatial_dist_px": dist_v,
            "geom_score": None, "app_similarity": app_sim, "app_mode": app_m,
            "rejection_reason": "NEG_GRAPH_VETO",
        })
    for t_id, h_id, c_val in app_vetoed:
        gap_v, dist_v, _s, app_m = _pair_metrics(t_id, h_id)
        aflink_rejected_details.append({
            "tail_id": int(t_id), "head_id": int(h_id), "method": "aflink_appearance_veto",
            "accepted": False, "gap_frames": gap_v, "spatial_dist_px": dist_v,
            "geom_score": None, "app_similarity": round(float(c_val), 4) if np.isfinite(c_val) else None,
            "app_mode": app_m, "rejection_reason": "APP_FLOOR_VETO",
        })
    for t_id, h_id in geom_refused:
        gap_v, dist_v, app_sim, app_m = _pair_metrics(t_id, h_id)
        aflink_rejected_details.append({
            "tail_id": int(t_id), "head_id": int(h_id), "method": "aflink_geometric",
            "accepted": False, "gap_frames": gap_v, "spatial_dist_px": dist_v,
            "geom_score": None, "app_similarity": app_sim, "app_mode": app_m,
            "rejection_reason": "GEOM_REQUIRE_APP_REFUSED",
        })
    for t_id, h_id, rsn in conflict_rejected:
        gap_v, dist_v, app_sim, app_m = _pair_metrics(t_id, h_id)
        aflink_rejected_details.append({
            "tail_id": int(t_id), "head_id": int(h_id), "method": "aflink_geometric",
            "accepted": False, "gap_frames": gap_v, "spatial_dist_px": dist_v,
            "geom_score": round(cand_score_map.get((t_id, h_id), 0.0), 4),
            "app_similarity": app_sim, "app_mode": app_m, "rejection_reason": rsn,
        })

    stats = {
        "n_tracks_before": n_tracks_before,
        "n_candidates"   : n_candidates,
        "n_accepted"     : n_accepted,
        "n_tracks_after" : n_tracks_after,
        "n_vetoed"       : n_vetoed,
        "n_app_vetoed"   : n_app_vetoed,
        "n_geom_refused" : n_geom_refused,
        "n_conflict_rejected": len(conflict_rejected),
        # --- 1b attribution EDGE LISTS (additive; counts above are unchanged) ---
        "aflink_accepted_edges"    : [(int(a), int(b)) for a, b in accepted_pairs],
        "aflink_app_vetoed_edges"  : [(int(a), int(b), float(c)) for a, b, c in app_vetoed],
        "aflink_geom_refused_edges": [(int(a), int(b)) for a, b in geom_refused],
        "aflink_conflict_rejected_edges": [(int(a), int(b), r) for a, b, r in conflict_rejected],
        "aflink_accepted_details"  : aflink_accepted_details,
        "aflink_rejected_details"  : aflink_rejected_details,
        "aflink_id_map"            : {int(k): int(v) for k, v in id_map.items()},
    }

    log.info(
        "[AFLink] Tracks before=%d  after=%d  (reduction=%d, %.1f%%)",
        n_tracks_before,
        n_tracks_after,
        n_tracks_before - n_tracks_after,
        100.0 * (n_tracks_before - n_tracks_after) / max(n_tracks_before, 1),
    )

    return stitched_df, stats


# ---------------------------------------------------------------------------
# G1 / arm-4b — appearance-LED casual connector (additive PROPOSER)
# ---------------------------------------------------------------------------
# X1 (2026-07-03) verdict: appearance PROPOSES tracklet stitches ranked by arm-E cosine >= floor;
# geometry only VETOES via the generous stabilized-distance GATE. This is a SEPARATE additive pass from
# run_aflink() above (the motion-dominant geometric stitcher + §4b veto). It carries NO neg-graph /
# temporal-overlap veto and NO lambda-blend — X1 §3/§6 proved all three monotone-worse for casual re-acq.
# The ONLY geometric veto is the generous GATE, applied on RAW pixel centroids (X1 §4/§6 demoted
# stabilized-coordinate wiring; the GATE is well above ORB drift so raw == stabilized for the veto).


def _track_centroids_and_frames(
    df: pd.DataFrame,
) -> Tuple[Dict[int, Dict[int, Tuple[float, float]]], Dict[int, Set[int]]]:
    """Per-track {frame_id: (cx, cy)} centroids and frame sets, for the GATE overlap distance.

    Overlapping tracklets (42% of true casual matches — X1 §3) have no A-before-B endpoint, so the
    GATE distance for them is the median per-frame centroid distance over their shared frames. This
    mirrors ``scripts/probe_stabilized/stabilize_eval.d_stab`` minus the affine composition (drift <<
    GATE ⇒ raw coordinates, per the config note on AFLINK_APP_STAB_GATE_PX).
    """
    cen: Dict[int, Dict[int, Tuple[float, float]]] = {}
    frames: Dict[int, Set[int]] = {}
    for tid, grp in df.groupby("track_id"):
        d: Dict[int, Tuple[float, float]] = {}
        for r in grp.itertuples(index=False):
            cx = (float(r.x1) + float(r.x2)) / 2.0
            cy = (float(r.y1) + float(r.y2)) / 2.0
            d[int(r.frame_id)] = (cx, cy)
        cen[int(tid)] = d
        frames[int(tid)] = set(d)
    return cen, frames


def _app_within_gap(a: TrackletSummary, c: TrackletSummary, max_gap: int) -> bool:
    """True only if A and C are strictly temporally disjoint with a positive gap <= max_gap.

    Co-present / overlapping pairs are OUT of the connector's scope: arm-4b was validated on
    strict-after re-acq only. Merging co-present fragments starves the one-to-one assignment of
    strict re-acq pairs and produces duplicate (track_id, frame_id) rows (parked P2, FINDINGS §22).
    """
    # One tracklet must END before the other STARTS, with a positive gap within window.
    if a.end_frame < c.start_frame:
        gap = c.start_frame - a.end_frame
    elif c.end_frame < a.start_frame:
        gap = a.start_frame - c.end_frame
    else:
        return False            # overlap / co-present → not a strict re-acq candidate
    return 0 < gap <= max_gap


def _gate_distance(
    a: int,
    c: int,
    summ: Dict[int, TrackletSummary],
    cen: Dict[int, Dict[int, Tuple[float, float]]],
    frames: Dict[int, Set[int]],
) -> float:
    """Raw-pixel GATE distance between tracklets A and C (mirrors stabilize_eval.d_stab, affine-free).

    Overlap ⇒ median centroid distance over shared frames (same frame ⇒ no composition needed even in
    the eval). Disjoint ⇒ the earlier tracklet's last centroid to the later tracklet's first centroid.
    """
    shared = frames[a] & frames[c]
    if shared:
        ds = [
            float(np.hypot(cen[a][f][0] - cen[c][f][0], cen[a][f][1] - cen[c][f][1]))
            for f in shared
        ]
        return float(np.median(ds))
    sa, sc = summ[a], summ[c]
    if sc.start_frame >= sa.end_frame:        # A earlier: A.last -> C.first
        return _euclidean(sa.last_cx, sa.last_cy, sc.first_cx, sc.first_cy)
    if sa.start_frame >= sc.end_frame:        # C earlier: C.last -> A.first
        return _euclidean(sc.last_cx, sc.last_cy, sa.first_cx, sa.first_cy)
    # Interleaved but frame-disjoint (rare) — fall back to A.last -> C.first.
    return _euclidean(sa.last_cx, sa.last_cy, sc.first_cx, sc.first_cy)


def run_aflink_appearance_lead(
    df: pd.DataFrame,
    track_app: Dict[int, TrackAppearance],
    app_floor: float,
    gate_px: float,
    max_gap: int,
    sim_fn: AppSimFn = masked_mean_cosine,
    split_derived_ids: Optional[Set[int]] = None,
    forbidden_pairs: Optional[Set[frozenset]] = None,
    restitch_floor: Optional[float] = None,
    restitch_max_gap: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Additive arm-4b appearance-led stitch pass (G1). Runs AFTER the geometric AFLink.

    For every unordered tracklet pair strictly disjoint within ``max_gap`` (gap>0), rank by arm-E cosine and
    accept iff ``cosine >= app_floor`` AND ``raw GATE distance <= gate_px``. Assignment reuses the
    existing AFLink discipline — greedy one-to-one (best cosine first) over the accepted-eligible pairs
    (``_greedy_assign``) + chain resolution to a canonical lower id (``_resolve_chains``) — so a
    fragmented player is stitched transitively while each tracklet's tail/head is claimed once.

    Args:
        df       : Stage-6 tracks to stitch further (typically the geometric-AFLink output). Same schema.
        track_app: {track_id: arm-E TrackAppearance}, built from THIS df's original-box detections
                   (post-geometric relabel), so a merged track's descriptor covers all its members.
        app_floor: Absolute arm-E cosine floor (REID_APP_SIM_FLOOR).
        gate_px  : Generous raw-pixel distance veto ceiling (AFLINK_APP_STAB_GATE_PX).
        max_gap  : Max temporal gap for a candidate pair (AFLINK_APP_MAX_GAP_FRAMES).
        sim_fn   : Pluggable pairwise arm-E similarity (default masked_mean_cosine — vis-weighted per
                   swin6 Part C.2; pass mean_cosine for the legacy equal-weight metric).
        split_derived_ids: scoped-#1 — set of split-derived track ids (both halves of every Stage-5c split).
                   When provided (SPLIT_RESTITCH_ENABLED), a candidate pair with >=1 side in this set uses
                   ``restitch_floor``/``restitch_max_gap`` instead of the global ``app_floor``/``max_gap``.
                   None ⇒ scoped policy inert ⇒ byte-identical to the pre-scoped proposer.
        forbidden_pairs: set of frozenset({earlier_id, later_id}) — a split's own two halves; HARD-VETOED
                   (never re-merged). Only consulted when split_derived_ids is provided.
        restitch_floor/restitch_max_gap: the scoped floor/gap for split-provenance pairs (SPLIT_RESTITCH_*).

    Returns:
        (stitched_df, stats) — stitched_df has the same schema/rows with track_ids remapped; stats
        carries the proposer counters (n_app_lead_*), plus n_app_lead_scoped_* when the scoped policy is on.
    """
    summaries = _build_summaries(df)
    summ: Dict[int, TrackletSummary] = {s.track_id: s for s in summaries}
    cen, frames = _track_centroids_and_frames(df)
    tids = sorted(summ.keys())
    all_track_ids: Set[int] = set(tids)
    n_tracks_before = len(tids)

    # scoped-#1 split-provenance re-stitch: active only when the caller supplies the provenance set.
    _scoped = split_derived_ids is not None
    _split_ids: Set[int] = split_derived_ids or set()
    _forbidden: Set[frozenset] = forbidden_pairs or set()
    _r_floor = restitch_floor if restitch_floor is not None else app_floor
    _r_gap = restitch_max_gap if restitch_max_gap is not None else max_gap
    # widest gap we must enumerate to so scoped pairs beyond the global ceiling are still seen.
    _enum_gap = max(max_gap, _r_gap) if _scoped else max_gap

    log.info(
        "[AFLink][APP-LEAD] arm-4b proposer: %d tracks, floor=%.4f, GATE=%.1fpx, max_gap=%d, "
        "tracks_with_app=%d.%s",
        n_tracks_before, app_floor, gate_px, max_gap, len(track_app),
        (" SCOPED-RESTITCH ON: %d split ids, floor=%.4f, max_gap=%d, %d forbidden pairs."
         % (len(_split_ids), _r_floor, _r_gap, len(_forbidden))) if _scoped else "",
    )

    candidates: List[Tuple[float, int, int]] = []              # (cosine, tail_id, head_id) — best-first
    pair_info: Dict[Tuple[int, int], Tuple[float, float]] = {}  # (tail, head) -> (cosine, GATE dist)
    n_pairs_in_gap = n_abstain = n_floor_rej = n_gate_rej = 0
    n_scoped_pairs = n_scoped_restitched = n_forbidden_veto = 0

    for i in range(len(tids)):
        a = tids[i]
        for j in range(i + 1, len(tids)):
            c = tids[j]
            # Per-pair effective floor/gap: scoped ONLY when >=1 side is split-derived (else global => the
            # general population stays byte-identical).
            pair_scoped = _scoped and (a in _split_ids or c in _split_ids)
            if pair_scoped and frozenset((a, c)) in _forbidden:
                n_forbidden_veto += 1                        # a split's own two halves — never re-merge
                continue
            eff_floor = _r_floor if pair_scoped else app_floor
            eff_gap = _r_gap if pair_scoped else max_gap
            if not _app_within_gap(summ[a], summ[c], eff_gap):
                continue
            n_pairs_in_gap += 1
            if pair_scoped:
                n_scoped_pairs += 1

            aa = track_app.get(a)
            ab = track_app.get(c)
            if aa is None or ab is None:
                n_abstain += 1
                log.info(
                    "[AFLink][APP-LEAD] ABSTAIN %d <-> %d (no valid arm-E embedding on one side; "
                    "not proposed). running_abstain=%d",
                    a, c, n_abstain,
                )
                continue

            cos = float(sim_fn(aa, ab))
            if np.isnan(cos):                      # no jointly-visible parts (masked metric) => ABSTAIN
                n_abstain += 1
                log.info(
                    "[AFLink][APP-LEAD] ABSTAIN %d <-> %d (masked cosine NaN: no jointly-visible "
                    "parts; not proposed). running_abstain=%d",
                    a, c, n_abstain,
                )
                continue
            if cos < eff_floor:
                n_floor_rej += 1
                log.info(
                    "[AFLink][APP-LEAD][FLOOR] REJECT %d <-> %d (arm-E cos=%.4f < floor=%.4f%s: "
                    "different player). running_floor_rej=%d",
                    a, c, cos, eff_floor, " SCOPED" if pair_scoped else "", n_floor_rej,
                )
                continue

            dist = _gate_distance(a, c, summ, cen, frames)
            if dist > gate_px:
                n_gate_rej += 1
                log.warning(
                    "[AFLink][APP-LEAD][GATE] REJECT %d <-> %d (cos=%.4f but raw dist=%.1f > "
                    "GATE=%.1fpx: implausible traversal). running_gate_rej=%d",
                    a, c, cos, dist, gate_px, n_gate_rej,
                )
                continue

            # Direction for chain resolution: earlier (start, end, id) is the tail => strict DAG.
            ka = (summ[a].start_frame, summ[a].end_frame, a)
            kc = (summ[c].start_frame, summ[c].end_frame, c)
            tail, head = (a, c) if ka <= kc else (c, a)
            candidates.append((cos, tail, head))
            pair_info[(tail, head)] = (cos, dist)
            if pair_scoped:
                n_scoped_restitched += 1
            log.info(
                "[AFLink][APP-LEAD] eligible stitch %d --> %d (arm-E cos=%.4f, raw dist=%.1f "
                "<= GATE=%.1f)%s.",
                tail, head, cos, dist, gate_px, " [SCOPED-RESTITCH]" if pair_scoped else "",
            )

    n_eligible = len(candidates)
    log.warning(
        "[AFLink][APP-LEAD] proposer summary: pairs_in_gap=%d  eligible=%d  abstain=%d  "
        "floor_rej=%d  gate_rej=%d.%s",
        n_pairs_in_gap, n_eligible, n_abstain, n_floor_rej, n_gate_rej,
        (" SCOPED: scoped_pairs=%d scoped_eligible=%d forbidden_veto=%d."
         % (n_scoped_pairs, n_scoped_restitched, n_forbidden_veto)) if _scoped else "",
    )

    # Conflict-safe greedy one-to-one (best cosine first) + chain resolution
    candidates.sort(key=lambda x: x[0], reverse=True)
    accepted_pairs, app_lead_conflicts = _greedy_assign_safe(candidates, frames)
    n_accepted = len(accepted_pairs)

    for tail_id, head_id in accepted_pairs:
        acc_cos, acc_dist = pair_info[(tail_id, head_id)]
        log.warning(
            "[AFLink][APP-LEAD][ACCEPT] stitch %d --> %d (arm-E cos=%.4f, raw dist=%.1f).",
            tail_id, head_id, acc_cos, acc_dist,
        )

    id_map = _resolve_chains(accepted_pairs, all_track_ids)

    canonical_to_members: Dict[int, List[int]] = {}
    for orig_id, canon_id in id_map.items():
        canonical_to_members.setdefault(canon_id, []).append(orig_id)
    for canon_id, members in sorted(canonical_to_members.items()):
        if len(members) > 1:
            log.warning(
                "[AFLink][APP-LEAD] appearance-merged into track_id=%d: %s",
                canon_id, sorted(members),
            )

    stitched_df = df.copy()
    stitched_df["track_id"] = stitched_df["track_id"].map(id_map)
    nan_track_ids = int(stitched_df["track_id"].isna().sum())
    if nan_track_ids > 0:
        raise RuntimeError(
            f"[AFLink][APP-LEAD] CRITICAL: {nan_track_ids} rows have NaN track_id after remap. "
            "Bug in _resolve_chains() — some IDs were not mapped."
        )
    stitched_df["track_id"] = stitched_df["track_id"].astype("int64")
    stitched_df = stitched_df.sort_values(["track_id", "frame_id"]).reset_index(drop=True)

    n_tracks_after = stitched_df["track_id"].nunique()
    app_lead_accepted_details = []
    for t_id, h_id in accepted_pairs:
        acc_cos, acc_dist = pair_info[(t_id, h_id)]
        sa, sb = summ[t_id], summ[h_id]
        app_lead_accepted_details.append({
            "tail_id": int(t_id), "head_id": int(h_id), "method": "aflink_app_lead",
            "accepted": True,
            "gap_frames": int(sb.start_frame - sa.end_frame),
            "spatial_dist_px": round(float(acc_dist), 2),
            "geom_score": None,
            "app_similarity": round(float(acc_cos), 4),
            "app_mode": "appearance_lead",
        })
    app_lead_rejected_details = []
    for t_id, h_id, rsn in app_lead_conflicts:
        acc_cos, acc_dist = pair_info[(t_id, h_id)]
        sa, sb = summ[t_id], summ[h_id]
        app_lead_rejected_details.append({
            "tail_id": int(t_id), "head_id": int(h_id), "method": "aflink_app_lead",
            "accepted": False,
            "gap_frames": int(sb.start_frame - sa.end_frame),
            "spatial_dist_px": round(float(acc_dist), 2),
            "geom_score": None,
            "app_similarity": round(float(acc_cos), 4),
            "app_mode": "appearance_lead",
            "rejection_reason": rsn,
        })

    stats = {
        "n_app_lead_pairs_in_gap": n_pairs_in_gap,
        "n_app_lead_eligible"    : n_eligible,
        "n_app_lead_abstain"     : n_abstain,
        "n_app_lead_floor_rej"   : n_floor_rej,
        "n_app_lead_gate_rej"    : n_gate_rej,
        "n_app_lead_accepted"    : n_accepted,
        "n_app_lead_conflict_rejected": len(app_lead_conflicts),
        "n_app_lead_before"      : n_tracks_before,
        "n_app_lead_after"       : n_tracks_after,
        "n_app_lead_scoped_pairs"     : n_scoped_pairs,
        "n_app_lead_scoped_eligible"  : n_scoped_restitched,
        "n_app_lead_forbidden_veto"   : n_forbidden_veto,
        "app_lead_accepted_pairs"     : list(accepted_pairs),   # (tail,head) post-greedy — for scoring/audit
        "app_lead_accepted_details"   : app_lead_accepted_details,
        "app_lead_rejected_details"   : app_lead_rejected_details,
        "app_lead_id_map"             : {int(k): int(v) for k, v in id_map.items()},
    }
    log.warning(
        "[AFLink][APP-LEAD] tracks before=%d  after=%d  (appearance merges reduced %d).",
        n_tracks_before, n_tracks_after, n_tracks_before - n_tracks_after,
    )
    return stitched_df, stats

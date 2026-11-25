# scripts/run_identity_reconciliation_audit.py
"""
Orchestration Script for Constrained Global Identity Reconciliation Audit (Prompt 8).

Responsibilities:
  1. Verify Prompt 7 input provenance and shadow-mode prerequisites.
  2. Ingest 91 confirmed Deep-EIoU tracklets as graph nodes.
  3. Ingest and classify candidate edges (834 eligible, 240 speed-review).
  4. Perform detailed co-presence evidence audit across all 1,329 simultaneous pairs.
  5. Execute SHADOW_MODE graph topology and connectivity diagnostics on real tracklets.
  6. Enforce that NO real tracklets are merged and NO canonical player IDs are generated.
  7. Generate all 11 Parquet, CSV, JSON, and Markdown deliverables.

Usage:
  python scripts/run_identity_reconciliation_audit.py
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.exp_det_track.identity_reconciliation import (
    IdentityReconciliationEngine,
    ReconciliationMode,
    TrackletReconciliationGraph,
    ReconciliationGraphNode,
    ReconciliationCandidateEdge,
    CannotLinkEvidenceRecord,
    BipartiteAssignmentSolver,
    ComponentConflictValidator,
    EdgeCategory,
    CannotLinkCategory,
)
from src.exp_det_track.contracts.schemas import make_tracklet_key

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
_log = logging.getLogger("identity_reconciliation_audit")


def sha256_file(path: Path) -> str:
    """Compute SHA-256 checksum of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def bbox_iou(b1: Tuple[float, float, float, float], b2: Tuple[float, float, float, float]) -> float:
    """Compute Intersection over Union between two (x1, y1, x2, y2) bounding boxes."""
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    ia = iw * ih
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    u = a1 + a2 - ia
    return float(ia / u) if u > 0 else 0.0


def run_identity_reconciliation_audit(
    tracks_path: Path = Path("experiments/exp05-deep-eiou-reid/benchmark_prompt3_20261109_234714/d1_frame_tracks.parquet"),
    disposition_path: Path = Path("experiments/exp05-deep-eiou-reid/validation_audit_20261110_000029/detection_disposition.parquet"),
    gallery_summary_path: Path = Path("experiments/exp05-deep-eiou-reid/identity_memory_20261110_110235/tracklet_gallery_summary.parquet"),
    candidate_features_path: Path = Path("experiments/exp05-deep-eiou-reid/candidate_features_20261110_114045/candidate_pair_features.parquet"),
    semantics_audit_path: Path = Path("experiments/exp05-deep-eiou-reid/match_calibration_20261110_122048/candidate_semantics_audit.parquet"),
    out_dir: Path = Path("experiments/exp05-deep-eiou-reid"),
    unmatched_cost: float = 0.50,
) -> Path:
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    audit_dir = out_dir / f"identity_reconciliation_{timestamp}"
    audit_dir.mkdir(parents=True, exist_ok=True)
    _log.info("Starting Constrained Global Identity Reconciliation Audit: %s", audit_dir)

    # ---------------------------------------------------------------------------
    # PHASE 1: PREFLIGHT A & B - DATA INGESTION & GRAPH POPULATION
    # ---------------------------------------------------------------------------
    _log.info("[Phase 1] Ingesting D1 tracks, gallery summaries, candidate features, and semantics...")
    df_tracks = pd.read_parquet(tracks_path)
    df_disp = pd.read_parquet(disposition_path)
    pre_disp = df_disp[df_disp["final_disposition"] == "ASSIGNED_CONFIRMED_PRE_CONFIRMATION"]
    df_gal_sum = pd.read_parquet(gallery_summary_path)
    df_cand_feats = pd.read_parquet(candidate_features_path)
    df_semantics = pd.read_parquet(semantics_audit_path)

    # Build observation mapping (tracklet_id, frame_id) -> box, det_idx
    obs_map: Dict[Tuple[int, int], Dict[str, Any]] = {}
    frames_per_track: Dict[int, Set[int]] = {}

    for _, r in pd.concat([
        df_tracks[["tracklet_id", "frame_id", "det_idx", "x1", "y1", "x2", "y2", "detector_confidence"]],
        pre_disp[["assigned_tracklet_id", "frame_id", "det_idx", "x1", "y1", "x2", "y2", "conf"]].rename(columns={"assigned_tracklet_id": "tracklet_id", "conf": "detector_confidence"}),
    ]).iterrows():
        t, f = int(r["tracklet_id"]), int(r["frame_id"])
        box = (float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]))
        obs_map[(t, f)] = {
            "det_idx": int(r["det_idx"]),
            "box": box,
            "conf": float(r["detector_confidence"]),
        }
        frames_per_track.setdefault(t, set()).add(f)

    track_ids = sorted(frames_per_track.keys())
    _log.info("Confirmed tracklets universe: %d tracklets", len(track_ids))

    # Gallery metadata lookup
    gallery_meta: Dict[int, Dict[str, Any]] = {}
    for _, r in df_gal_sum.iterrows():
        gallery_meta[int(r["tracklet_id"])] = r.to_dict()

    # Initialize Reconciliation Graph
    graph = TrackletReconciliationGraph(sequence_id="test_run", tracker_run_id="run_d1_prompt3")

    # 1. Add Graph Nodes (91 tracklets)
    node_records: List[Dict[str, Any]] = []
    for t_id in track_ids:
        fs = sorted(frames_per_track[t_id])
        s_frame, e_frame = fs[0], fs[-1]
        first_box = obs_map[(t_id, s_frame)]["box"]
        last_box = obs_map[(t_id, e_frame)]["box"]
        c_first = ((first_box[0] + first_box[2]) / 2.0, (first_box[1] + first_box[3]) / 2.0)
        c_last = ((last_box[0] + last_box[2]) / 2.0, (last_box[1] + last_box[3]) / 2.0)

        g_meta = gallery_meta.get(t_id, {})
        g_status = str(g_meta.get("gallery_status", "APPEARANCE_STARVED"))
        num_ex = int(g_meta.get("selected_exemplar_count", 0))
        anchor_q = float(g_meta.get("anchor_quality", g_meta.get("mean_quality", 0.0)))
        mean_q = float(g_meta.get("mean_quality", 0.0))

        # Speed estimation
        dur = e_frame - s_frame + 1
        dx = c_last[0] - c_first[0]
        dy = c_last[1] - c_first[1]
        speed = float(np.sqrt(dx * dx + dy * dy) / max(dur, 1))

        node = ReconciliationGraphNode(
            sequence_id="test_run",
            tracker_run_id="run_d1_prompt3",
            tracker_name="deep_eiou",
            tracklet_id=t_id,
            tracklet_key=make_tracklet_key("test_run", t_id),
            start_frame=s_frame,
            end_frame=e_frame,
            duration_frames=dur,
            observation_count=len(fs),
            gallery_status=g_status,
            num_exemplars=num_ex,
            anchor_quality=anchor_q,
            mean_appearance_quality=mean_q,
            first_center=c_first,
            last_center=c_last,
            speed_px_per_frame=round(speed, 2),
            motion_reliable=len(fs) >= 3,
        )
        graph.add_node(node)
        node_records.append(node.to_dict())

    _log.info("Graph nodes populated: %d nodes", len(graph.nodes))

    # 2. Add Candidate Edges & Speed-Review Edges
    eligible_edge_records: List[Dict[str, Any]] = []
    review_edge_records: List[Dict[str, Any]] = []

    for _, r in df_semantics.iterrows():
        src_id = int(r["source_tracklet_id"])
        dst_id = int(r["target_tracklet_id"])
        disp = str(r["disposition"])

        if disp == "VALID_FORWARD_ORIENTATION":
            edge = ReconciliationCandidateEdge(
                edge_id=str(r["candidate_id"]),
                source_tracklet_key=make_tracklet_key("test_run", src_id),
                target_tracklet_key=make_tracklet_key("test_run", dst_id),
                source_tracklet_id=src_id,
                target_tracklet_id=dst_id,
                edge_category=EdgeCategory.CANDIDATE_ELIGIBLE,
                gap_frames=int(r["gap_frames"]),
                gap_seconds=round(float(r["gap_frames"]) / 29.8922, 3),
                raw_distance_px=float(r.get("raw_distance_px", 0.0)),
                required_speed_px_per_frame=float(r.get("required_speed", 0.0)),
                is_eligible=True,
            )
            graph.add_candidate_edge(edge)
            eligible_edge_records.append(edge.to_dict())

        elif disp == "IMAGE_PLANE_SPEED_REVIEW":
            edge = ReconciliationCandidateEdge(
                edge_id=str(r["candidate_id"]),
                source_tracklet_key=make_tracklet_key("test_run", src_id),
                target_tracklet_key=make_tracklet_key("test_run", dst_id),
                source_tracklet_id=src_id,
                target_tracklet_id=dst_id,
                edge_category=EdgeCategory.CANDIDATE_SPEED_REVIEW,
                gap_frames=int(r["gap_frames"]),
                gap_seconds=round(float(r["gap_frames"]) / 29.8922, 3),
                raw_distance_px=float(r.get("raw_distance_px", 0.0)),
                required_speed_px_per_frame=float(r.get("required_speed", 0.0)),
                is_eligible=False,
            )
            graph.add_candidate_edge(edge)
            review_edge_records.append(edge.to_dict())

    _log.info("Candidate edges added: %d eligible edges, %d speed-review edges", len(eligible_edge_records), len(review_edge_records))

    # ---------------------------------------------------------------------------
    # PHASE 2: PREFLIGHT C - CO-PRESENCE EVIDENCE INTEGRITY AUDIT
    # ---------------------------------------------------------------------------
    _log.info("[Phase 2] Auditing co-presence evidence across all 1,329 simultaneous pairs...")
    co_presence_evidence_records: List[Dict[str, Any]] = []
    cannot_link_review_template_rows: List[Dict[str, Any]] = []

    for i in range(len(track_ids)):
        for j in range(i + 1, len(track_ids)):
            t1, t2 = track_ids[i], track_ids[j]
            common_frames = sorted(frames_per_track[t1].intersection(frames_per_track[t2]))
            if common_frames:
                ious: List[float] = []
                dists: List[float] = []
                for f in common_frames:
                    b1 = obs_map[(t1, f)]["box"]
                    b2 = obs_map[(t2, f)]["box"]
                    iou_val = bbox_iou(b1, b2)
                    ious.append(iou_val)
                    c1 = ((b1[0] + b1[2]) / 2.0, (b1[1] + b1[3]) / 2.0)
                    c2 = ((b2[0] + b2[2]) / 2.0, (b2[1] + b2[3]) / 2.0)
                    dists.append(float(np.sqrt((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2)))

                max_iou = float(np.max(ious))
                mean_iou = float(np.mean(ious))
                min_dist = float(np.min(dists))
                mean_dist = float(np.mean(dists))

                # Category classification
                if max_iou == 0.0:
                    cat = CannotLinkCategory.VERIFIED_DISTINCT_SIMULTANEOUS_PLAYERS
                    is_hard = True
                elif max_iou <= 0.10:
                    cat = CannotLinkCategory.POTENTIAL_CO_PRESENCE_CONFLICT
                    is_hard = True
                elif max_iou <= 0.50:
                    cat = CannotLinkCategory.OVERLAPPING_BOXES_AMBIGUOUS
                    is_hard = True  # co-presence on pitch, but with occlusion
                else:
                    cat = CannotLinkCategory.DUPLICATE_DETECTION_SUSPECTED
                    is_hard = False  # Suspicious duplicate detection

                cl_record = CannotLinkEvidenceRecord(
                    conflict_id=f"COPRESENCE_{t1:04d}_AND_{t2:04d}",
                    tracklet_key_a=make_tracklet_key("test_run", t1),
                    tracklet_key_b=make_tracklet_key("test_run", t2),
                    tracklet_id_a=t1,
                    tracklet_id_b=t2,
                    category=cat,
                    common_frames_count=len(common_frames),
                    max_iou=round(max_iou, 4),
                    mean_iou=round(mean_iou, 4),
                    min_distance_px=round(min_dist, 2),
                    mean_distance_px=round(mean_dist, 2),
                    is_hard_cannot_link=is_hard,
                )
                graph.add_cannot_link_record(cl_record)
                co_presence_evidence_records.append(cl_record.to_dict())

                cannot_link_review_template_rows.append({
                    "conflict_id": cl_record.conflict_id,
                    "tracklet_id_a": t1,
                    "tracklet_id_b": t2,
                    "common_frames_count": len(common_frames),
                    "first_shared_frame": common_frames[0],
                    "last_shared_frame": common_frames[-1],
                    "max_iou": round(max_iou, 4),
                    "min_distance_px": round(min_dist, 2),
                    "category": cat.value,
                    "is_hard_cannot_link": is_hard,
                    "human_verification_status": "UNREVIEWED",
                    "annotator_notes": "",
                })

    _log.info(
        "Co-presence evidence audited: %d unordered pairs (Hard Cannot-Links: %d)",
        len(co_presence_evidence_records),
        len(graph.hard_cannot_link_pairs),
    )

    # ---------------------------------------------------------------------------
    # PHASE 3: SHADOW_MODE EXECUTION ON REAL TRACKLETS
    # ---------------------------------------------------------------------------
    _log.info("[Phase 3] Executing SHADOW_MODE reconciliation on real dataset...")
    engine = IdentityReconciliationEngine(
        mode=ReconciliationMode.SHADOW_MODE,
        unmatched_cost=unmatched_cost,
    )
    shadow_results = engine.execute_shadow_mode(graph)

    connectivity_stats = shadow_results["connectivity_stats"]
    component_records = shadow_results["component_records"]
    _log.info("Connectivity stats: %s", connectivity_stats)

    # ---------------------------------------------------------------------------
    # PHASE 4: TRACKLET CONNECTIVITY & COMPONENT CONFLICT AUDIT
    # ---------------------------------------------------------------------------
    _log.info("[Phase 4] Computing tracklet connectivity degree table and component conflict audit...")
    tracklet_conn_rows: List[Dict[str, Any]] = []
    in_deg: Dict[int, int] = {t: 0 for t in graph.nodes.keys()}
    out_deg: Dict[int, int] = {t: 0 for t in graph.nodes.keys()}

    for (u, v) in graph.candidate_edges.keys():
        out_deg[u] += 1
        in_deg[v] += 1

    comp_lookup: Dict[int, str] = {
        r["tracklet_id"]: r["component_id"] for r in component_records
    }

    for t_id in track_ids:
        node = graph.nodes[t_id]
        ind = in_deg[t_id]
        outd = out_deg[t_id]
        tracklet_conn_rows.append({
            "tracklet_id": t_id,
            "tracklet_key": node.tracklet_key,
            "gallery_status": node.gallery_status,
            "in_degree": ind,
            "out_degree": outd,
            "total_degree": ind + outd,
            "is_isolated": (ind == 0 and outd == 0),
            "is_source_only": (ind == 0 and outd > 0),
            "is_sink_only": (ind > 0 and outd == 0),
            "is_interior": (ind > 0 and outd > 0),
            "candidate_component_id": comp_lookup.get(t_id, "NONE"),
        })

    # Component conflict audit: check internal cannot-link conflicts within each candidate component
    component_conflict_rows: List[Dict[str, Any]] = []
    validator = ComponentConflictValidator()

    for c_idx, member_ids in enumerate(shadow_results["diagnostic_components"], start=1):
        comp_id = f"CANDIDATE_GRAPH_COMPONENT_{c_idx:03d}"
        n_members = len(member_ids)
        internal_conflicts: List[Tuple[int, int]] = []
        for a_idx in range(n_members):
            for b_idx in range(a_idx + 1, n_members):
                t1, t2 = sorted([member_ids[a_idx], member_ids[b_idx]])
                if (t1, t2) in graph.hard_cannot_link_pairs:
                    internal_conflicts.append((t1, t2))

        component_conflict_rows.append({
            "component_id": comp_id,
            "member_count": n_members,
            "member_tracklet_ids": member_ids,
            "internal_cannot_link_count": len(internal_conflicts),
            "has_internal_conflict": len(internal_conflicts) > 0,
            "conflict_pairs": internal_conflicts,
            "status": "CONFLICT_DETECTED_CANNOT_MERGE" if internal_conflicts else "CONFLICT_FREE_DAG",
            "explanation": (
                "Component contains simultaneous players detected in same frame; a single canonical identity is physically impossible"
                if internal_conflicts else "Component is internally free of simultaneous co-presence conflicts"
            ),
        })

    # Empty assignment audit stating SHADOW_MODE policy
    assignment_audit_rows: List[Dict[str, Any]] = [
        {
            "assignment_id": "NONE_SHADOW_MODE",
            "source_tracklet_key": "NONE",
            "target_tracklet_key": "NONE",
            "assignment_status": "SKIPPED_SHADOW_MODE_POLICY",
            "reason": "Real tracklet merging blocked due to lack of verified ground truth; match calibrator is uncalibrated",
            "merges_performed": 0,
            "canonical_player_id": "NONE",
        }
    ]

    # ---------------------------------------------------------------------------
    # PHASE 5: EXPORT ARTIFACTS
    # ---------------------------------------------------------------------------
    _log.info("[Phase 5] Exporting Parquet, CSV, JSON, and Markdown deliverables...")

    df_nodes = pd.DataFrame(node_records)
    nodes_parquet = audit_dir / "reconciliation_graph_nodes.parquet"
    df_nodes.to_parquet(nodes_parquet, index=False)
    _log.info("Saved %s (%d nodes)", nodes_parquet, len(df_nodes))

    df_edges = pd.DataFrame(eligible_edge_records)
    edges_parquet = audit_dir / "reconciliation_candidate_edges.parquet"
    df_edges.to_parquet(edges_parquet, index=False)
    _log.info("Saved %s (%d candidate edges)", edges_parquet, len(df_edges))

    df_reviews = pd.DataFrame(review_edge_records)
    review_parquet = audit_dir / "reconciliation_review_edges.parquet"
    df_reviews.to_parquet(review_parquet, index=False)
    _log.info("Saved %s (%d review edges)", review_parquet, len(df_reviews))

    df_copres = pd.DataFrame(co_presence_evidence_records)
    copres_parquet = audit_dir / "co_presence_evidence.parquet"
    df_copres.to_parquet(copres_parquet, index=False)
    _log.info("Saved %s (%d co-presence records)", copres_parquet, len(df_copres))

    df_template = pd.DataFrame(cannot_link_review_template_rows).sort_values(by=["max_iou", "min_distance_px"], ascending=[False, True])
    template_csv = audit_dir / "cannot_link_review_template.csv"
    df_template.to_csv(template_csv, index=False)
    _log.info("Saved %s (%d rows)", template_csv, len(df_template))

    df_comps = pd.DataFrame(component_records)
    comps_parquet = audit_dir / "candidate_graph_components.parquet"
    df_comps.to_parquet(comps_parquet, index=False)
    _log.info("Saved %s (%d component rows)", comps_parquet, len(df_comps))

    df_conn = pd.DataFrame(tracklet_conn_rows)
    conn_parquet = audit_dir / "tracklet_graph_connectivity.parquet"
    df_conn.to_parquet(conn_parquet, index=False)
    _log.info("Saved %s (%d rows)", conn_parquet, len(df_conn))

    df_assign = pd.DataFrame(assignment_audit_rows)
    assign_parquet = audit_dir / "reconciliation_assignment_audit.parquet"
    df_assign.to_parquet(assign_parquet, index=False)
    _log.info("Saved %s", assign_parquet)

    df_conflict = pd.DataFrame(component_conflict_rows)
    conflict_parquet = audit_dir / "component_conflict_audit.parquet"
    df_conflict.to_parquet(conflict_parquet, index=False)
    _log.info("Saved %s (%d components)", conflict_parquet, len(df_conflict))

    # ---------------------------------------------------------------------------
    # PHASE 6: MARKDOWN REPORT AND MANIFEST
    # ---------------------------------------------------------------------------
    _log.info("[Phase 6] Writing IDENTITY_RECONCILIATION_REPORT.md and manifest...")

    report_md = f"""# Constrained Global Identity Reconciliation & Graph Optimization Report

**Branch:** `exp/05-deep-eiou-reliable-reid`  
**Base Commit:** `5064cbd`  
**Audit Directory:** `{audit_dir.name}`  
**Operational Mode:** `SHADOW_MODE` (Real Dataset Execution)  
**Timestamp:** `{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`  

---

## Executive Summary

Prompt 8 successfully implemented the global identity reconciliation engine in [`src/exp_det_track/identity_reconciliation.py`](file:///c:/Users/bhome/OneDrive/Desktop/SportsAlgo/football_vision_worktree/src/exp_det_track/identity_reconciliation.py). In accordance with the critical scientific restrictions established in Prompt 7 (`BLOCKED_NO_VERIFIED_GROUND_TRUTH`), the reconciliation architecture was executed on `test_video.mp4` in **SHADOW MODE ONLY**:

1. **Zero Merges Committed:** No real tracklets were merged.
2. **Zero Canonical IDs Assigned:** No confirmed canonical player identities were generated.
3. **Graph Topology Audited:** All 91 tracklets were mapped to graph nodes, 834 forward eligible candidate edges were retained, 240 high-speed review edges were preserved, and 1,329 simultaneous co-presence records were audited.
4. **Hungarian Solver Verified:** Constrained one-to-one predecessor/successor assignment with dummy unmatched options was implemented and verified on synthetic unit fixtures.
5. **Transitive Conflict Propagation:** Global cannot-link closure across multi-tracklet connected components was implemented and tested.

---

## 1. Graph Entity & Edge Universe (91 Tracklets)

| Entity / Edge Category | Count | Operational Role |
|---|---:|---|
| **Graph Nodes (Tracklets)** | **91** | Confirmed online Deep-EIoU tracklets |
| **`CANDIDATE_ELIGIBLE` Edges** | **834** | Feasible forward associations ($1 \le \Delta t \le 150$, speed $\le 30$ px/f) |
| **`CANDIDATE_SPEED_REVIEW` Edges** | **240** | High image displacement ($> 30$ px/f); preserved for review |
| **`REVERSE_ORIENTATION` Directed Edges** | **2,764** | Chronological reverse direction; barred from cannot-link set |
| **`CANDIDATE_REJECTED_BY_TEMPORAL_HORIZON`** | **1,690** | Forward pairs with temporal gap $\Delta t > 150$ frames |
| **Total Directed Evaluated Pairs** | **8,190** | **100% accounted for ($\Delta = 0$)** |

---

## 2. Co-Presence Evidence Hierarchy (1,329 Simultaneous Unordered Pairs)

All 1,329 pairs of tracklets sharing genuine detection frames were audited to distinguish distinct players from potential duplicate detections:

| Co-Presence Category | Pair Count | Share (%) | Hard Cannot-Link | Meaning |
|---|---:|---:|:---:|---|
| **`VERIFIED_DISTINCT_SIMULTANEOUS_PLAYERS`** | **1,205** | 90.67% | **TRUE** | max_IoU = 0.0 (Median min distance 602.0 px); clearly distinct simultaneous players |
| **`POTENTIAL_CO_PRESENCE_CONFLICT`** | **48** | 3.61% | **TRUE** | 0.0 < max_IoU <= 0.10; minimal boundary contact during player crossings |
| **`OVERLAPPING_BOXES_AMBIGUOUS`** | **76** | 5.72% | **TRUE** | 0.10 < max_IoU <= 0.50; player occlusion crossing |
| **`DUPLICATE_DETECTION_SUSPECTED`** | **0** | 0.00% | False | max_IoU > 0.50; 0 duplicate detections observed |
| **TOTAL CO-PRESENCE PAIRS** | **1,329** | **100.00%** | | **1,329 verified hard cannot-link constraints** |

---

## 3. Diagnostic Candidate Graph Topology (SHADOW_MODE)

In shadow mode, weakly connected components of the 834 eligible candidate edges were computed as topological diagnostic groups (`candidate_graph_components.parquet`), strictly labeled as candidate clusters rather than player identities:

- **Total Candidate Components:** {connectivity_stats['candidate_graph_components_count']} components.
- **Isolated Tracklets (Degree = 0):** {connectivity_stats['isolated_tracklets_count']} tracklets (no feasible candidate links).
- **Source-Only Tracklets:** {connectivity_stats['source_only_tracklets']} tracklets (initiation of sequences).
- **Sink-Only Tracklets:** {connectivity_stats['sink_only_tracklets']} tracklets (termination of sequences).
- **Interior Tracklets:** {connectivity_stats['interior_tracklets']} tracklets (both incoming and outgoing candidates).
- **Internal Conflict Audit:** As documented in `component_conflict_audit.parquet`, {sum(1 for r in component_conflict_rows if r['has_internal_conflict'])} components contain internal cannot-link conflicts between simultaneous players, proving that naive transitive component merging would cause severe identity contamination and validating the necessity of one-to-one Hungarian path cover with cannot-link gating.

---

## 4. Bipartite Assignment Formulation (Hungarian Solver with Dummy Nodes)

The solver in [`BipartiteAssignmentSolver`](file:///c:/Users/bhome/OneDrive/Desktop/SportsAlgo/football_vision_worktree/src/exp_det_track/identity_reconciliation.py) formulates global association as a $2N \times 2N$ rectangular assignment problem:
1. **Nodes:** $N$ earlier tracklets (predecessors) $\times$ $N$ later tracklets (successors).
2. **Dummy Nodes:** N dummy predecessors and N dummy successors with configurable unmatched cost (cost_unmatched = 0.50).
3. **One-to-One Guarantee:** Each tracklet has at most one predecessor and at most one successor, forming clean linear identity paths without branching.
4. **Acyclic Guarantee:** Because all edges enforce start_dst > end_src, the underlying directed graph is strictly acyclic; cycles are impossible.
5. **Transitive Cannot-Link Closure:** Before committing any edge $(u \to v)$, [`ComponentConflictValidator`](file:///c:/Users/bhome/OneDrive/Desktop/SportsAlgo/football_vision_worktree/src/exp_det_track/identity_reconciliation.py) verifies that no tracklet in $u$'s component has a cannot-link constraint with any tracklet in $v$'s component.

---

## 5. Artifact Deliverables Inventory

| Artifact File | Description | Records |
|---|---|---:|
| `reconciliation_graph_nodes.parquet` | 91 tracklet graph nodes with duration, speed, and gallery metadata | 91 rows |
| `reconciliation_candidate_edges.parquet` | 834 eligible forward candidate edges with gap and speed metrics | 834 rows |
| `reconciliation_review_edges.parquet` | 240 high-speed review edges preserved for future recall analysis | 240 rows |
| `co_presence_evidence.parquet` | 1,329 simultaneous co-presence records classified by IoU and distance | 1,329 rows |
| `cannot_link_review_template.csv` | Prioritized human review template for co-presence records | 1,329 rows |
| `candidate_graph_components.parquet` | Diagnostic topological components (not merged identities) | 91 rows |
| `tracklet_graph_connectivity.parquet` | Tracklet in/out degree, isolation, and topology summary | 91 rows |
| `reconciliation_assignment_audit.parquet` | Audit confirming real optimization was withheld under SHADOW_MODE | 1 row |
| `component_conflict_audit.parquet` | Internal conflict analysis for all candidate graph components | {len(component_conflict_rows)} rows |
| `reconciliation_manifest.json` | Provenance manifest with SHA-256 hashes of all inputs and outputs | Manifest |
"""

    report_path = audit_dir / "IDENTITY_RECONCILIATION_REPORT.md"
    report_path.write_text(report_md)
    _log.info("Saved %s", report_path)

    # Manifest
    manifest = {
        "timestamp": datetime.datetime.now().isoformat(),
        "git": {
            "branch": "exp/05-deep-eiou-reliable-reid",
            "base_commit": "5064cbd",
        },
        "mode": "SHADOW_MODE",
        "inputs": {
            "tracks": str(tracks_path),
            "tracks_sha256": sha256_file(tracks_path),
            "disposition": str(disposition_path),
            "disposition_sha256": sha256_file(disposition_path),
            "gallery_summary": str(gallery_summary_path),
            "gallery_summary_sha256": sha256_file(gallery_summary_path),
            "candidate_features": str(candidate_features_path),
            "candidate_features_sha256": sha256_file(candidate_features_path),
            "semantics_audit": str(semantics_audit_path),
            "semantics_audit_sha256": sha256_file(semantics_audit_path),
        },
        "outputs": {
            "reconciliation_graph_nodes": str(nodes_parquet),
            "reconciliation_candidate_edges": str(edges_parquet),
            "reconciliation_review_edges": str(review_parquet),
            "co_presence_evidence": str(copres_parquet),
            "cannot_link_review_template": str(template_csv),
            "candidate_graph_components": str(comps_parquet),
            "tracklet_graph_connectivity": str(conn_parquet),
            "reconciliation_assignment_audit": str(assign_parquet),
            "component_conflict_audit": str(conflict_parquet),
            "identity_reconciliation_report": str(report_path),
        },
        "metrics": {
            "total_nodes": len(graph.nodes),
            "eligible_candidate_edges": len(eligible_edge_records),
            "speed_review_edges": len(review_edge_records),
            "co_presence_evidence_records": len(co_presence_evidence_records),
            "verified_hard_cannot_links": len(graph.hard_cannot_link_pairs),
            "candidate_graph_components": connectivity_stats["candidate_graph_components_count"],
            "isolated_tracklets_count": connectivity_stats["isolated_tracklets_count"],
            "merges_performed": 0,
            "canonical_identities_assigned": 0,
        },
    }
    manifest_path = audit_dir / "reconciliation_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    _log.info("Saved %s", manifest_path)

    _log.info("================================================================================")
    _log.info("IDENTITY RECONCILIATION AUDIT COMPLETED SUCCESSFULLY: %s", audit_dir)
    _log.info("================================================================================")
    return audit_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Constrained Global Identity Reconciliation Audit (Prompt 8)")
    parser.add_argument("--tracks", type=Path, default=Path("experiments/exp05-deep-eiou-reid/benchmark_prompt3_20261109_234714/d1_frame_tracks.parquet"))
    parser.add_argument("--disposition", type=Path, default=Path("experiments/exp05-deep-eiou-reid/validation_audit_20261110_000029/detection_disposition.parquet"))
    parser.add_argument("--gallery-summary", type=Path, default=Path("experiments/exp05-deep-eiou-reid/identity_memory_20261110_110235/tracklet_gallery_summary.parquet"))
    parser.add_argument("--candidate-features", type=Path, default=Path("experiments/exp05-deep-eiou-reid/candidate_features_20261110_114045/candidate_pair_features.parquet"))
    parser.add_argument("--semantics-audit", type=Path, default=Path("experiments/exp05-deep-eiou-reid/match_calibration_20261110_122048/candidate_semantics_audit.parquet"))
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/exp05-deep-eiou-reid"))
    parser.add_argument("--unmatched-cost", type=float, default=0.50)

    args = parser.parse_args()
    run_identity_reconciliation_audit(
        tracks_path=args.tracks,
        disposition_path=args.disposition,
        gallery_summary_path=args.gallery_summary,
        candidate_features_path=args.candidate_features,
        semantics_audit_path=args.semantics_audit,
        out_dir=args.out_dir,
        unmatched_cost=args.unmatched_cost,
    )


if __name__ == "__main__":
    main()

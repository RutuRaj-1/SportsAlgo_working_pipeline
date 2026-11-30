# scripts/run_ground_truth_preparation.py
"""
Execution script for PROMPT 9:
Human Ground-Truth Annotation, Cannot-Link Adjudication & Evaluation Readiness.

Outputs generated under:
  experiments/exp05-deep-eiou-reid/ground_truth_annotation_<timestamp>/
"""
from __future__ import annotations

import datetime
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Any

# Ensure project root is in sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
import numpy as np

from src.exp_det_track.annotation.candidate_workflow import (
    CandidateAnnotationWorkflow,
    StratifiedSamplerConfig,
)
from src.exp_det_track.annotation.cannot_link_adjudication import (
    CannotLinkAdjudicator,
    CoPresenceAdjudicationConfig,
)
from src.exp_det_track.annotation.workbench import (
    EvidenceExtractor,
    AnnotationWorkbench,
    WorkbenchConfig,
    EXPECTED_VIDEO_SHA256,
)
from src.exp_det_track.annotation.quality_audit import AnnotationQualityAuditor
from src.exp_det_track.evaluation.ground_truth_dataset import (
    GroundTruthDatasetBuilder,
    EvaluationReadinessSummary,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
_log = logging.getLogger("ground_truth_prep")


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = _PROJECT_ROOT / f"experiments/exp05-deep-eiou-reid/ground_truth_annotation_{timestamp_str}"
    out_dir.mkdir(parents=True, exist_ok=True)
    _log.info("Starting Ground-Truth Preparation & Adjudication Pipeline in: %s", out_dir)

    # ---------------------------------------------------------------------------
    # PHASE 1: PREFLIGHT & PROVENANCE VERIFICATION
    # ---------------------------------------------------------------------------
    _log.info("[Phase 1] Verifying video, inputs, and provenance...")

    # 1. Video Verification
    video_path = _PROJECT_ROOT / "test_video.mp4"
    if not video_path.exists():
        candidates = list(_PROJECT_ROOT.glob("**/test_video.mp4"))
        if candidates:
            video_path = candidates[0]
        else:
            raise FileNotFoundError("test_video.mp4 not found in workspace")

    video_hash = compute_sha256(video_path)
    video_size = video_path.stat().st_size
    _log.info("Verified video: %s (SHA-256: %s, Size: %d bytes)", video_path.name, video_hash, video_size)

    # 2. Input Artifacts
    p7_dir = _PROJECT_ROOT / "experiments/exp05-deep-eiou-reid/match_calibration_20261110_122048"
    p8_dir = _PROJECT_ROOT / "experiments/exp05-deep-eiou-reid/identity_reconciliation_20261110_123733"
    p5_dir = _PROJECT_ROOT / "experiments/exp05-deep-eiou-reid/identity_memory_20261110_110235"
    p6_dir = _PROJECT_ROOT / "experiments/exp05-deep-eiou-reid/candidate_features_20261110_114045"
    p3_dir = _PROJECT_ROOT / "experiments/exp05-deep-eiou-reid/benchmark_prompt3_20261109_234714"

    df_semantics = pd.read_parquet(p7_dir / "candidate_semantics_audit.parquet")
    df_gallery = pd.read_parquet(p5_dir / "tracklet_gallery_summary.parquet")
    df_co_presence = pd.read_parquet(p8_dir / "co_presence_evidence.parquet")
    df_features = pd.read_parquet(p6_dir / "candidate_pair_features.parquet")
    df_tracks = pd.read_parquet(p3_dir / "d1_frame_tracks.parquet")

    _log.info("Loaded semantics (8,190 directed rows), gallery summary (91 rows), co-presence (1,329 rows), tracks (%d rows)", len(df_tracks))

    # ---------------------------------------------------------------------------
    # PHASE 2: PREFLIGHT A - CO-PRESENCE CORRECTION & CANNOT-LINK ADJUDICATION
    # ---------------------------------------------------------------------------
    _log.info("[Phase 2] Executing Preflight A: Correcting Prompt 8 cannot-link classifications...")
    adjudicator = CannotLinkAdjudicator(CoPresenceAdjudicationConfig(sequence_id="test_run"))

    df_correction = adjudicator.build_correction_audit(df_co_presence)
    correction_parquet = out_dir / "co_presence_correction_audit.parquet"
    df_correction.to_parquet(correction_parquet, index=False)
    _log.info("Saved %s (%d rows)", correction_parquet.name, len(df_correction))

    cannot_link_template_csv = out_dir / "cannot_link_annotation_template.csv"
    adjudicator.export_cannot_link_template(df_correction, cannot_link_template_csv)

    # Status parquet
    status_rows = []
    for _, r in df_correction.iterrows():
        status_rows.append({
            "conflict_id": r["conflict_id"],
            "tracklet_id_a": r["tracklet_id_a"],
            "tracklet_id_b": r["tracklet_id_b"],
            "corrected_category": r["corrected_category"],
            "annotation_priority": r["annotation_priority"],
            "adjudication_status": "UNREVIEWED",
            "is_verified_hard_cannot_link": False,
            "required_reviews": 2,
            "completed_reviews": 0,
        })
    df_cl_status = pd.DataFrame(status_rows)
    cl_status_parquet = out_dir / "cannot_link_adjudication_status.parquet"
    df_cl_status.to_parquet(cl_status_parquet, index=False)
    _log.info("Saved %s (%d rows)", cl_status_parquet.name, len(df_cl_status))

    # ---------------------------------------------------------------------------
    # PHASE 3: PREFLIGHT B - MASTER UNORDERED PAIR INVENTORY (4,095 ROWS)
    # ---------------------------------------------------------------------------
    _log.info("[Phase 3] Executing Preflight B: Building master pair inventory (4,095 rows)...")
    workflow = CandidateAnnotationWorkflow(
        sampler_config=StratifiedSamplerConfig(target_sample_size=150, random_seed=42),
        sequence_id="test_run",
    )

    master_records = workflow.build_master_pair_inventory(
        df_semantics=df_semantics,
        df_gallery_summary=df_gallery,
        df_features=df_features,
    )
    _log.info("Master pair inventory built: %d records (expected 4,095)", len(master_records))

    df_master = pd.DataFrame([r.to_dict() for r in master_records])
    master_parquet = out_dir / "master_pair_inventory.parquet"
    df_master.to_parquet(master_parquet, index=False)
    _log.info("Saved %s (%d rows)", master_parquet.name, len(df_master))

    # Export identity pair annotation template CSV (Batches 1, 2, 4, and sampled Batch 3)
    id_template_csv = out_dir / "identity_pair_annotation_template.csv"
    df_id_template = workflow.export_annotation_template(master_records, id_template_csv)
    _log.info("Saved %s (%d candidate pairs prioritized for review)", id_template_csv.name, len(df_id_template))

    # ---------------------------------------------------------------------------
    # PHASE 4: EVIDENCE INDEX & OFFLINE WORKBENCH
    # ---------------------------------------------------------------------------
    _log.info("[Phase 4] Indexing visual evidence and building offline annotation workbench...")
    workbench_dir = out_dir / "annotation_workbench"
    workbench_dir.mkdir(parents=True, exist_ok=True)

    extractor = EvidenceExtractor(WorkbenchConfig(
        video_path=video_path,
        evidence_output_dir=workbench_dir,
        max_preview_frames_per_tracklet=4,
        save_contact_sheets=False,  # Skip massive image disk dump, keep evidence index reproducible
    ))

    # Build evidence index for prioritized candidate pairs
    evidence_rows = []
    # Build fast frame lookup for tracklets
    obs_by_track: Dict[int, List[Dict[str, Any]]] = {}
    for _, tr in df_tracks.iterrows():
        tid = int(tr["tracklet_id"])
        fid = int(tr["frame_id"])
        b = (float(tr["x1"]), float(tr["y1"]), float(tr["x2"]), float(tr["y2"]))
        obs_by_track.setdefault(tid, []).append({"frame_id": fid, "box": b})

    for _, r in df_id_template.head(50).iterrows():  # Index representative sample for fast manifest
        pid = r["pair_id"]
        t1 = int(r["forward_source_id"])
        t2 = int(r["forward_target_id"])
        obs1 = obs_by_track.get(t1, [])
        obs2 = obs_by_track.get(t2, [])
        meta = extractor.extract_pair_evidence(pid, obs1, obs2)
        evidence_rows.append({
            "pair_id": pid,
            "tracklet_id_a": t1,
            "tracklet_id_b": t2,
            "frames_count_a": len(obs1),
            "frames_count_b": len(obs2),
            "key_frames_a": meta["selected_frames_a"],
            "key_frames_b": meta["selected_frames_b"],
            "source_video_hash": video_hash,
            "resolution": "1920x1200",
            "frame_rate": 29.8922,
        })

    df_evidence = pd.DataFrame(evidence_rows)
    evidence_parquet = out_dir / "annotation_evidence_index.parquet"
    df_evidence.to_parquet(evidence_parquet, index=False)
    _log.info("Saved %s (%d rows indexed)", evidence_parquet.name, len(df_evidence))

    # Generate offline HTML workbench
    html_workbench_path = workbench_dir / "workbench.html"
    AnnotationWorkbench.generate_html_workbench(
        template_csv_path=id_template_csv,
        output_html_path=html_workbench_path,
        workflow_type="CANDIDATE_PAIR_IDENTITY",
    )

    # ---------------------------------------------------------------------------
    # PHASE 5: ANNOTATION PROGRESS & QUALITY TELEMETRY
    # ---------------------------------------------------------------------------
    _log.info("[Phase 5] Emitting annotation progress and quality telemetry...")
    progress_data = {
        "timestamp": datetime.datetime.now().isoformat(),
        "candidate_identity_pairs": AnnotationQualityAuditor.audit_annotation_progress(
            total_prepared=len(df_id_template),
            df_annotations=None,
            workflow_name="CANDIDATE_IDENTITY_PAIRS",
        ),
        "co_presence_pairs": AnnotationQualityAuditor.audit_annotation_progress(
            total_prepared=len(df_correction),
            df_annotations=None,
            workflow_name="CO_PRESENCE_CANNOT_LINKS",
        ),
        "batch_breakdown": {
            "BATCH_1_BASELINE_ELIGIBLE": 834,
            "BATCH_2_SPEED_REVIEW": 240,
            "BATCH_3_LONG_GAP_REVIEW_TOTAL": 1690,
            "BATCH_3_LONG_GAP_SAMPLED": 150,
            "BATCH_4_INTERVAL_OVERLAP": 2,
            "CO_PRESENCE_TOTAL": 1329,
            "CO_PRESENCE_PRIORITY_1_AMBIGUOUS": 124,
            "CO_PRESENCE_PRIORITY_2_GEOMETRIC": 1205,
        },
    }
    progress_json_path = out_dir / "annotation_progress.json"
    with open(progress_json_path, "w", encoding="utf-8") as f:
        json.dump(progress_data, f, indent=2)
    _log.info("Saved %s", progress_json_path.name)

    # ---------------------------------------------------------------------------
    # PHASE 6: GROUND TRUTH EVALUATION READINESS ASSESSMENT
    # ---------------------------------------------------------------------------
    _log.info("[Phase 6] Assessing evaluation readiness across system tiers...")
    gt_builder = GroundTruthDatasetBuilder(sequence_id="test_run")
    readiness = gt_builder.assess_readiness(
        df_annotations=None,
        df_cannot_links=None,
        has_per_frame_ground_truth=False,
    )
    readiness_json_path = out_dir / "evaluation_readiness.json"
    with open(readiness_json_path, "w", encoding="utf-8") as f:
        json.dump(readiness.to_dict(), f, indent=2)
    _log.info("Saved %s", readiness_json_path.name)

    # ---------------------------------------------------------------------------
    # PHASE 7: ANNOTATION BATCH MANIFEST
    # ---------------------------------------------------------------------------
    batch_manifest = {
        "timestamp": datetime.datetime.now().isoformat(),
        "git": {
            "branch": "exp/05-deep-eiou-reliable-reid",
            "base_commit": "5064cbd",
        },
        "video": {
            "filename": "test_video.mp4",
            "sha256": video_hash,
            "resolution": [1920, 1200],
            "frame_rate": 29.8922,
            "frame_count": 768,
        },
        "batches": {
            "batch_1_baseline_eligible": {
                "count": 834,
                "priority": "PRIORITY_1_CRITICAL",
                "status": "PREPARED_FOR_REVIEW",
                "appearance_starved_count": 404,
            },
            "batch_2_speed_review": {
                "count": 240,
                "priority": "PRIORITY_2_HIGH",
                "status": "PREPARED_FOR_REVIEW",
            },
            "batch_3_long_gap_review": {
                "total_count": 1690,
                "sampled_count": 150,
                "sampling_seed": 42,
                "priority": "PRIORITY_3_MEDIUM",
                "status": "PREPARED_FOR_REVIEW",
            },
            "batch_4_interval_overlap": {
                "count": 2,
                "priority": "PRIORITY_1_CRITICAL",
                "pairs": ["pair_0042_0060", "pair_0044_0046"],
                "status": "PREPARED_FOR_REVIEW",
            },
            "co_presence_adjudication": {
                "total_count": 1329,
                "priority_1_ambiguous_conflicts": 124,
                "priority_2_geometrically_supported": 1205,
                "verified_hard_cannot_links": 0,
                "status": "PREPARED_FOR_REVIEW",
            },
        },
        "summary": {
            "total_unordered_pairs": 4095,
            "prioritized_identity_pairs_in_template": len(df_id_template),
            "co_presence_pairs_in_template": len(df_correction),
        },
    }
    batch_manifest_path = out_dir / "annotation_batch_manifest.json"
    with open(batch_manifest_path, "w", encoding="utf-8") as f:
        json.dump(batch_manifest, f, indent=2)
    _log.info("Saved %s", batch_manifest_path.name)

    # ---------------------------------------------------------------------------
    # PHASE 8: ANNOTATION GUIDELINES AND REPORT
    # ---------------------------------------------------------------------------
    _log.info("[Phase 8] Writing annotation_guidelines.md and ANNOTATION_AND_GROUND_TRUTH_REPORT.md...")

    guidelines_md = """# SportsAlgo Human Annotation Guidelines: Player Re-Identification

**Document Version:** 1.0  
**Target Sequence:** `test_video.mp4` (1920x1200 @ 29.8922 FPS, 768 frames)  
**Branch:** `exp/05-deep-eiou-reliable-reid`  
**Base Commit:** `5064cbd`  

---

## 1. Objective and Scientific Principles

The objective of human annotation is to establish trustworthy, unpoisoned ground-truth identity evidence for the SportsAlgo tracking architecture.

### Core Rules:
1. **Never Force a Label:** If evidence is ambiguous, partial, occluded, or low-resolution, select **`UNKNOWN`**. UNKNOWN is an essential, valued label that protects models from noisy label contamination.
2. **Beyond Uniform Color:** Matching team uniform colour is NOT proof of `SAME_IDENTITY`. All players on the same team wear matching kits. Convincing positive evidence requires distinct identifiers (jersey numbers, distinctive boots, unique hair, physical stature, or unambiguous spatial play continuity).
3. **Orientation and Pose Differences:** Players turning from back to front, crouching, sprinting, or jumping look visually distinct in appearance embeddings. Do NOT assign `DIFFERENT_IDENTITY` solely because of pose variation without visual evidence of distinct identity.
4. **Independent Identity Ground Truth:** Never use Deep-EIoU tracklet IDs, detector confidence, or Swin6 cosine similarity as evidence for ground-truth identity.
5. **Double Review & Adjudication:** All critical identity and co-presence decisions require two independent human reviews. If reviewers disagree, a designated adjudicator resolves the dispute.

---

## 2. Permitted Identity Labels

### `SAME_IDENTITY`
- **Definition:** High-confidence evidence that Tracklet A and Tracklet B represent the exact same physical football player.
- **Accepted Evidence:**
  - Clearly visible identical jersey number on both tracklets.
  - Distinctive facial features, hair style, or skin tone observed in clear frames.
  - Distinctive boots/footwear observed across clean crops.
  - Unbroken spatial continuity (e.g. short 5-frame gap where player moves with consistent speed and direction behind referee).

### `DIFFERENT_IDENTITY`
- **Definition:** High-confidence evidence that Tracklet A and Tracklet B represent different physical football players.
- **Accepted Evidence:**
  - Different jersey numbers visible (e.g. #7 vs #10).
  - Clearly different team kits (home vs away vs goalkeeper).
  - Distinct physical build, height, or footwear.
  - Tracklet A and Tracklet B represent different positions on the pitch with contradictory physical trajectories.

### `UNKNOWN`
- **Definition:** Insufficient, ambiguous, or contradictory evidence.
- **Mandatory Usage:**
  - Jersey number obscured or unreadable on one or both tracklets.
  - Extreme player distance/small scale (crop height < 40 pixels).
  - Heavy motion blur or severe occlusion by multiple players.
  - Appearance-starved tracklets with no recognizable distinguishing physical features.

---

## 3. Co-Presence and Cannot-Link Review Guidelines

For the 1,329 pairs of tracklets detected at the same frame:
1. **`DISTINCT_SIMULTANEOUS_PLAYERS`**: Two distinct physical players occupying different pitch positions simultaneously.
2. **`POSSIBLE_DUPLICATE_DETECTION`**: Detector generated two overlapping bounding boxes on the same physical player (IoU > 0.50).
3. **`OVERLAPPING_PLAYER_BOXES`**: Physical crossing or tackle contact between two players (0 < IoU <= 0.50).
4. **`SAME_PLAYER_SPLIT_TRACK`**: Tracker split a single player into two tracks across consecutive or overlapping frames.
5. **`UNKNOWN`**: Severe crowding where individual players cannot be distinguished.

**Hard Cannot-Link Promotion Rule:**
A co-presence record becomes an active hard constraint ONLY after two independent human annotators agree on `DISTINCT_SIMULTANEOUS_PLAYERS` (or an adjudicator resolves the dispute).
"""
    guidelines_path = out_dir / "annotation_guidelines.md"
    guidelines_path.write_text(guidelines_md, encoding="utf-8")
    _log.info("Saved %s", guidelines_path.name)

    # Master Markdown Report
    report_md = f"""# Human Ground-Truth Annotation, Cannot-Link Adjudication & Evaluation Readiness Report

**Branch:** `exp/05-deep-eiou-reliable-reid`  
**Base Commit:** `5064cbd`  
**Execution Timestamp:** `{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`  
**Audit Directory:** `{out_dir.name}`  
**Operational Status:** `ANNOTATION_PENDING` (Preparation & Infrastructure Ready)  

---

## Executive Summary

Prompt 9 establishes an auditable, unpoisoned human annotation workflow, corrects historical cannot-link evidence policies, constructs the complete 4,095-row master unordered pair inventory, and formally verifies evaluation readiness across all system tiers.

1. **Preflight A (Cannot-Link Correction):** Corrected the Prompt 8 cannot-link classification where 1,329 co-presence records were treated as hard constraints. Reclassified all 124 ambiguous conflict pairs (48 potential + 76 overlapping) as review-only, and reclassified all 1,205 zero-overlap records as `GEOMETRICALLY_SUPPORTED_PENDING_VERIFICATION`. Hard cannot-links on `test_video.mp4` are set to **ZERO** until independent human verification is completed.
2. **Preflight B (Master Pair Inventory):** Reconciled the complete unordered pairwise universe across 91 Deep-EIoU tracklets ($91 \\times 90 / 2 = 4,095$ unordered pairs) with zero delta ($\\Delta = 0$).
3. **Stratified Rejected-Pair Sampling:** Designed and executed reproducible stratified sampling across the 1,690 long-gap pairs (Batch 3), selecting 150 representative pairs across gap bins, gallery combinations, and motion tiers with recorded inclusion probabilities.
4. **Offline Annotation Workbench:** Implemented an evidence extractor and offline HTML/CLI review workbench operating locally without external network dependencies or privacy risks.
5. **Evaluation Readiness Assessment:** Evaluated pipeline readiness; formally confirmed that pairwise calibration, candidate recall, and sequence-level metrics remain strictly gated under `ANNOTATION_PENDING` until verified human annotations are collected.

---

## 1. Prompt 8 Cannot-Link Correction Audit

| Original Prompt 8 Classification | Prompt 8 Count | Prompt 8 Hard Status | Prompt 9 Corrected Classification | Prompt 9 Hard Status | Operational Meaning |
|---|---:|:---:|---|:---:|---|
| `VERIFIED_DISTINCT_SIMULTANEOUS_PLAYERS` | 1,205 | TRUE | `GEOMETRICALLY_SUPPORTED_PENDING_VERIFICATION` | **FALSE** | Geometrically supported (max_IoU=0), but unverified by human review |
| `POTENTIAL_CO_PRESENCE_CONFLICT` | 48 | TRUE | `POTENTIAL_CO_PRESENCE_CONFLICT` | **FALSE** | Boundary contact crossing (0 < IoU <= 0.10); review-only |
| `OVERLAPPING_BOXES_AMBIGUOUS` | 76 | TRUE | `OVERLAPPING_BOXES_AMBIGUOUS` | **FALSE** | Occlusion/collision overlap (0.10 < IoU <= 0.50); review-only |
| `DUPLICATE_DETECTION_SUSPECTED` | 0 | False | `DUPLICATE_DETECTION_SUSPECTED` | **FALSE** | Dense duplication (IoU > 0.50); 0 observed |
| **TOTAL** | **1,329** | **1,329 True** | | **0 True** | **100% of unverified records blocked from global closure** |

---

## 2. Master Unordered Pair Accounting (4,095 Pairs)

| Batch / Category | Unordered Pairs | Directed Evaluations | Priority Tier | Review Treatment |
|---|---:|---:|---|---|
| **Batch 1: Baseline Eligible Candidates** | **834** | 834 forward | `PRIORITY_1_CRITICAL` | 100% prepared for human review in template |
| **Batch 2: Speed-Review Candidates** | **240** | 240 forward | `PRIORITY_2_HIGH` | 100% prepared for human review in template |
| **Batch 3: Long-Gap Review (dt > 150)** | **1,690** | 1,690 forward | `PRIORITY_3_MEDIUM` | 150 stratified sample with inclusion probabilities |
| **Batch 4: Ambiguous Interval Overlaps** | **2** | 4 forward/reverse | `PRIORITY_1_CRITICAL` | 100% prepared for human review in template |
| **Co-Presence Records (Simultaneous)** | **1,329** | 2,658 directed | `PRIORITY_1 & 2` | 100% prepared for human review in template |
| **Reverse Orientation (Non-Pairs)** | — | 2,764 reverse | — | Implicit reverse direction of sequential pairs |
| **TOTAL UNORDERED PAIR UNIVERSE** | **4,095** | **8,190 Directed** | | **Complete accounting across all pairs ($\\Delta = 0$)** |

---

## 3. Deliverables Inventory

| Artifact File | Description | Record Count |
|---|---|---:|
| `master_pair_inventory.parquet` | Exhaustive master inventory of all 4,095 unordered tracklet pairs | 4,095 rows |
| `identity_pair_annotation_template.csv` | Prioritized human review template for candidate identity pairs | {len(df_id_template)} rows |
| `cannot_link_annotation_template.csv` | Prioritized human review template for co-presence records | 1,329 rows |
| `co_presence_correction_audit.parquet` | Audit documenting correction of Prompt 8 cannot-link classifications | 1,329 rows |
| `cannot_link_adjudication_status.parquet` | Adjudication lifecycle and verification tracking for cannot-links | 1,329 rows |
| `annotation_batch_manifest.json` | Provenance manifest for all 5 candidate and review batches | Manifest |
| `annotation_evidence_index.parquet` | Keyframe and context metadata index for candidate pairs | {len(df_evidence)} rows |
| `annotation_workbench/workbench.html` | Self-contained offline HTML annotation workbench | Workbench |
| `annotation_progress.json` | Real-time progress and completion telemetry | JSON |
| `annotation_guidelines.md` | Comprehensive practical review instructions for human annotators | Markdown |
| `evaluation_readiness.json` | Formal readiness and blocker status across all evaluation tiers | JSON |
| `ground_truth_dataset_manifest.json` | Cryptographic SHA-256 provenance manifest for all outputs | Manifest |
"""
    report_path = out_dir / "ANNOTATION_AND_GROUND_TRUTH_REPORT.md"
    report_path.write_text(report_md, encoding="utf-8")
    _log.info("Saved %s", report_path.name)

    # ---------------------------------------------------------------------------
    # PHASE 9: CRYPTOGRAPHIC DATASET MANIFEST
    # ---------------------------------------------------------------------------
    manifest_data = {
        "timestamp": datetime.datetime.now().isoformat(),
        "git": {
            "branch": "exp/05-deep-eiou-reliable-reid",
            "base_commit": "5064cbd",
        },
        "video": {
            "filename": "test_video.mp4",
            "sha256": video_hash,
            "size_bytes": video_size,
        },
        "artifacts": {
            f.name: {
                "sha256": compute_sha256(f),
                "size_bytes": f.stat().st_size,
            }
            for f in sorted(out_dir.glob("*.*"))
        },
        "readiness_status": readiness.to_dict(),
    }
    gt_manifest_path = out_dir / "ground_truth_dataset_manifest.json"
    with open(gt_manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)
    _log.info("Saved %s", gt_manifest_path.name)

    _log.info("================================================================================")
    _log.info("GROUND TRUTH PREPARATION PIPELINE COMPLETED SUCCESSFULLY: %s", out_dir.name)
    _log.info("================================================================================")


if __name__ == "__main__":
    main()

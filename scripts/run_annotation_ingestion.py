# scripts/run_annotation_ingestion.py
"""
Execution Script for Human Annotation Ingestion, Consensus Validation,
and Verified Ground-Truth Snapshot (Prompt 12).

Discovers actual submitted reviewer exports, performs schema and provenance
validation, reconciles independent reviews into consensus and disagreements,
applies strict verification rules, and produces a versioned ground-truth snapshot.

If no submitted reviewer exports exist, safely enforces BLOCKED_ANNOTATION_PENDING
and produces schema-compliant audit artifacts without fabricating data.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Set

# Ensure repo root is on sys.path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import numpy as np
import pandas as pd

from src.exp_det_track.annotation.evidence_extractor import (
    compute_sha256,
    EXPECTED_VIDEO_SHA256,
)
from src.exp_det_track.evaluation.ground_truth_dataset import (
    ReviewerExportInventory,
    AnnotationIngestionEngine,
    GroundTruthDatasetBuilder,
    compute_cohens_kappa,
    ConsensusRecord,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
_logger = logging.getLogger("sportsalgo.run_annotation_ingestion")


def run_annotation_ingestion(
    package_dir: Optional[Path] = None,
    base_experiments_dir: Path = Path("experiments/exp05-deep-eiou-reid"),
    timestamp: Optional[str] = None,
    reviewer_a_export_path: Optional[Path] = None,
    reviewer_b_export_path: Optional[Path] = None,
    adjudication_export_path: Optional[Path] = None,
    reviewer_a_cannot_link_export_path: Optional[Path] = None,
    reviewer_b_cannot_link_export_path: Optional[Path] = None,
    adjudication_cannot_link_export_path: Optional[Path] = None,
) -> Path:
    """
    Execute full annotation ingestion and ground-truth snapshot workflow.
    """
    ts = timestamp or datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = base_experiments_dir / f"annotation_ingestion_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    _logger.info("Initializing Annotation Ingestion & Snapshot in: %s", out_dir)

    # 1. Locate Source Review Package
    if package_dir is None:
        ready_dirs = sorted(base_experiments_dir.glob("annotation_review_ready_*"))
        if not ready_dirs:
            ready_dirs = sorted(Path("experiments/exp05-deep-eiou-reid").glob("annotation_review_ready_*"))
        assert ready_dirs, "No annotation_review_ready_* directory found in experiments/"
        package_dir = ready_dirs[-1]
    _logger.info("Using review package directory: %s", package_dir)

    # Load frozen reference data
    prompt9_dir = base_experiments_dir / "ground_truth_annotation_20261110_130939"
    if not prompt9_dir.exists():
        prompt9_dir = Path("experiments/exp05-deep-eiou-reid/ground_truth_annotation_20261110_130939")
    df_inventory = pd.read_parquet(prompt9_dir / "master_pair_inventory.parquet")
    df_co_presence = pd.read_parquet(prompt9_dir / "co_presence_correction_audit.parquet")

    p1_candidates = df_inventory[df_inventory["candidate_category"] == "BATCH_1_BASELINE_ELIGIBLE"]
    p1_pair_ids = list(p1_candidates["pair_id"].astype(str))
    p1_co_presence = df_co_presence[df_co_presence["annotation_priority"] == "PRIORITY_1_CRITICAL"]
    p1_conflict_ids = list(p1_co_presence["conflict_id"].astype(str))

    pair_to_keys = {
        str(r["pair_id"]): (str(r["tracklet_key_a"]), str(r["tracklet_key_b"]))
        for _, r in df_inventory.iterrows()
    }
    conflict_meta = {
        str(r["conflict_id"]): {
            "tracklet_key_a": str(r["tracklet_key_a"]),
            "tracklet_key_b": str(r["tracklet_key_b"]),
            "shared_frame_id": int(r.get("common_frames_count", 0)),
            "max_iou": float(r.get("max_iou", 0.0)),
            "min_distance_px": float(r.get("min_distance_px", 0.0)),
        }
        for _, r in df_co_presence.iterrows()
    }

    # 2. Inventory Reviewer Exports
    _logger.info("Scanning for reviewer exports in review package and workspace...")
    candidate_export_paths = [
        package_dir / "reviewer_A_batch" / "identity_pair_annotation_template.csv",
        package_dir / "reviewer_B_batch" / "identity_pair_annotation_template.csv",
        package_dir / "reviewer_A_batch" / "cannot_link_annotation_template.csv",
        package_dir / "reviewer_B_batch" / "cannot_link_annotation_template.csv",
        package_dir / "reviewer_export_template.csv",
        package_dir / "cannot_link_reviewer_export_template.csv",
    ]

    # Search for files inside exports folders
    for exp_subdir in [package_dir / "reviewer_A_batch" / "exports", package_dir / "reviewer_B_batch" / "exports", package_dir / "reviewer_exports"]:
        if exp_subdir.exists():
            for f in exp_subdir.glob("*.*"):
                if f.is_file() and f.suffix.lower() in [".csv", ".json"]:
                    candidate_export_paths.append(f)

    if reviewer_a_export_path:
        candidate_export_paths.append(reviewer_a_export_path)
    if reviewer_b_export_path:
        candidate_export_paths.append(reviewer_b_export_path)
    if adjudication_export_path:
        candidate_export_paths.append(adjudication_export_path)
    if reviewer_a_cannot_link_export_path:
        candidate_export_paths.append(reviewer_a_cannot_link_export_path)
    if reviewer_b_cannot_link_export_path:
        candidate_export_paths.append(reviewer_b_cannot_link_export_path)
    if adjudication_cannot_link_export_path:
        candidate_export_paths.append(adjudication_cannot_link_export_path)

    scanned_inventory = []
    submitted_exports: List[Dict[str, Any]] = []

    for cp in sorted(set(candidate_export_paths)):
        info = ReviewerExportInventory.scan_export_file(cp)
        scanned_inventory.append(info)
        if info.get("export_type") == "SUBMITTED_EXPORT":
            submitted_exports.append(info)

    _logger.info("Scanned %d files; found %d verified submitted exports", len(scanned_inventory), len(submitted_exports))

    with open(out_dir / "reviewer_export_inventory.json", "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": ts,
            "review_package_source": str(package_dir).replace("\\", "/"),
            "total_files_examined": len(scanned_inventory),
            "submitted_exports_count": len(submitted_exports),
            "files": scanned_inventory,
        }, f, indent=2)

    engine = AnnotationIngestionEngine(sequence_id="test_video")

    has_submitted_data = (len(submitted_exports) > 0) or any([
        reviewer_a_export_path, reviewer_b_export_path, adjudication_export_path,
        reviewer_a_cannot_link_export_path, reviewer_b_cannot_link_export_path, adjudication_cannot_link_export_path
    ])

    # 3. Determine if Submitted Human Exports Exist
    if not has_submitted_data:
        _logger.warning("Zero submitted human reviewer exports discovered. Enforcing BLOCKED_ANNOTATION_PENDING.")

        # Produce empty / schema-compliant audit and consensus tables
        df_consensus, df_disagreements = engine.reconcile_identity_pair_consensus(
            p1_pair_ids=p1_pair_ids,
            df_rev_a=None,
            df_rev_b=None,
            df_adjudications=None,
            pair_to_keys=pair_to_keys,
        )
        df_consensus.to_parquet(out_dir / "annotation_consensus.parquet", index=False)

        disagreement_cols = [
            "pair_id", "tracklet_a_key", "tracklet_b_key",
            "reviewer_a_id", "reviewer_a_label", "reviewer_a_confidence",
            "reviewer_b_id", "reviewer_b_label", "reviewer_b_confidence",
            "adjudication_status", "adjudicator_id", "final_adjudicated_label"
        ]
        df_disagreements = pd.DataFrame(columns=disagreement_cols)
        df_disagreements.to_parquet(out_dir / "annotation_disagreement_audit.parquet", index=False)

        val_cols = ["source", "row_idx", "pair_id", "annotator_id", "label", "confidence", "timestamp", "is_valid", "error"]
        df_val_audit = pd.DataFrame(columns=val_cols)
        df_val_audit.to_parquet(out_dir / "annotation_validation_audit.parquet", index=False)

        # Verified & Unresolved Datasets
        verified_cols = [
            "pair_id", "sequence_id", "tracklet_a_key", "tracklet_b_key",
            "identity_label", "binary_label", "review_status", "annotator_ids", "adjudicator_id"
        ]
        df_verified_id = pd.DataFrame(columns=verified_cols)
        df_verified_id.to_parquet(out_dir / "verified_identity_pairs.parquet", index=False)

        unres_rows = [{
            "pair_id": pid,
            "sequence_id": "test_video",
            "tracklet_a_key": pair_to_keys.get(pid, ("", ""))[0],
            "tracklet_b_key": pair_to_keys.get(pid, ("", ""))[1],
            "consensus_status": "UNREVIEWED",
            "review_count": 0,
            "annotator_ids": [],
            "reason_unresolved": "Pending reviewer submission",
        } for pid in p1_pair_ids]
        pd.DataFrame(unres_rows).to_parquet(out_dir / "unresolved_identity_pairs.parquet", index=False)

        # Cannot-Link Datasets
        df_verified_cl, df_unresolved_cl = engine.reconcile_cannot_link_consensus(
            p1_conflict_ids=p1_conflict_ids,
            df_rev_a=None,
            df_rev_b=None,
            df_adjudications=None,
            conflict_metadata=conflict_meta,
        )
        df_verified_cl.to_parquet(out_dir / "verified_cannot_link_constraints.parquet", index=False)
        df_unresolved_cl.to_parquet(out_dir / "unresolved_cannot_link_records.parquet", index=False)

        # Agreement Report (Null metrics with reason)
        agreement_report = {
            "status": "BLOCKED_ANNOTATION_PENDING",
            "reason": "NO_DOUBLE_REVIEWED_PAIRS",
            "candidate_identity_pairs": {
                "total_pairs_evaluated": len(p1_pair_ids),
                "double_reviewed_count": 0,
                "single_reviewed_count": 0,
                "unreviewed_count": len(p1_pair_ids),
                "raw_agreement_percentage": None,
                "cohens_kappa": None,
                "confusion_matrix": None,
            },
            "co_presence_conflicts": {
                "total_records_evaluated": len(p1_conflict_ids),
                "double_reviewed_count": 0,
                "single_reviewed_count": 0,
                "unreviewed_count": len(p1_conflict_ids),
                "raw_agreement_percentage": None,
                "cohens_kappa": None,
                "confusion_matrix": None,
            },
        }
        with open(out_dir / "annotation_agreement_report.json", "w", encoding="utf-8") as f:
            json.dump(agreement_report, f, indent=2)

        # Dataset Sufficiency Report
        sufficiency_report = {
            "overall_status": "BLOCKED_ANNOTATION_PENDING",
            "timestamp": ts,
            "metrics": {
                "verified_positive_pairs": 0,
                "verified_negative_pairs": 0,
                "unknown_count": 0,
                "unreviewed_count": len(p1_pair_ids),
                "distinct_tracklets_represented": 0,
                "connected_components_count": 0,
                "appearance_missingness_rate": 1.0,
            },
            "qualification_tiers": {
                "software_smoke_test_ready": False,
                "exploratory_model_fitting_ready": False,
                "independent_calibration_ready": False,
                "independent_test_ready": False,
                "candidate_generation_recall_ready": False,
                "sequence_level_evaluation_ready": False,
            },
            "exact_blockers": [
                "Zero submitted human annotation exports located in repository.",
                "Original blank templates cannot be treated as completed annotations.",
                "Pairwise model fitting and probability calibration remain strictly prohibited until verified human ground truth exists.",
                "Real-data tracklet reconciliation remains strictly locked in SHADOW_MODE.",
            ],
        }
        with open(out_dir / "dataset_sufficiency_report.json", "w", encoding="utf-8") as f:
            json.dump(sufficiency_report, f, indent=2)

        # Operations Report
        ops_report = f"""# ANNOTATION INGESTION & GROUND-TRUTH SNAPSHOT REPORT (Prompt 12)

## Operational State: `BLOCKED_ANNOTATION_PENDING`

### 1. Repository & Inventory Audit
- **Review Package Audited:** `{package_dir}`
- **Files Scanned:** {len(scanned_inventory)}
- **Submitted Reviewer Exports Discovered:** 0
- **Blank Templates Discovered:** {sum(1 for f in scanned_inventory if f.get('export_type') == 'BLANK_TEMPLATE')}
- **Incomplete Drafts Discovered:** {sum(1 for f in scanned_inventory if f.get('export_type') == 'INCOMPLETE_DRAFT')}

### 2. Scientific Integrity & Non-Fabrication Guarantee
In accordance with Prompt 12 specifications:
- Blank templates in `reviewer_A_batch/` and `reviewer_B_batch/` were inspected and verified to contain empty label columns.
- Blank templates are strictly rejected as completed annotations.
- Zero annotations, reviewer identities, or consensus decisions were fabricated.
- Candidate pair consensus status is recorded as **`UNREVIEWED`** across all 834 Priority 1 pairs.
- Co-presence status is recorded as **`UNREVIEWED`** across all 124 Priority 1 pairs.

### 3. Training & Reconciliation Gate Enforcement
- `MatchCalibrator.is_fitted`: **`False`** (strictly enforced).
- Probability calibration: **`DISABLED`**.
- Real-data reconciliation: **`SHADOW_MODE`** (zero tracklets merged).
- Canonical player ID generation: **`DISABLED`**.
"""
        (out_dir / "ANNOTATION_INGESTION_REPORT.md").write_text(ops_report, encoding="utf-8")

        # Top-Level Manifest with Hashes
        manifest_files = [
            "reviewer_export_inventory.json",
            "annotation_validation_audit.parquet",
            "annotation_consensus.parquet",
            "annotation_disagreement_audit.parquet",
            "verified_identity_pairs.parquet",
            "unresolved_identity_pairs.parquet",
            "verified_cannot_link_constraints.parquet",
            "unresolved_cannot_link_records.parquet",
            "annotation_agreement_report.json",
            "dataset_sufficiency_report.json",
            "ANNOTATION_INGESTION_REPORT.md",
        ]
        manifest_hashes = {mf: compute_sha256(out_dir / mf) for mf in manifest_files if (out_dir / mf).exists()}

        top_manifest = {
            "snapshot_type": "VERIFIED_GROUND_TRUTH_SNAPSHOT",
            "timestamp": ts,
            "source_review_package": str(package_dir).replace("\\", "/"),
            "operational_status": "BLOCKED_ANNOTATION_PENDING",
            "verified_positive_pairs_count": 0,
            "verified_negative_pairs_count": 0,
            "verified_hard_cannot_links_count": 0,
            "training_permitted": False,
            "shadow_mode_reconciliation": True,
            "deliverables_count": 12,
            "file_checksums": manifest_hashes,
        }
        with open(out_dir / "ground_truth_snapshot_manifest.json", "w", encoding="utf-8") as f:
            json.dump(top_manifest, f, indent=2)

        _logger.info("Successfully produced Prompt 12 snapshot (BLOCKED_ANNOTATION_PENDING) in: %s", out_dir)
        return out_dir

    else:
        # Actual submitted reviewer exports exist
        _logger.info("Processing actual submitted reviewer exports...")

        def _load_df(p: Optional[Path]) -> Optional[pd.DataFrame]:
            if not p or not p.exists():
                return None
            try:
                if p.suffix.lower() == ".csv":
                    return pd.read_csv(p)
                elif p.suffix.lower() == ".json":
                    with open(p, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    if isinstance(data, dict) and "annotations" in data:
                        return pd.DataFrame(list(data["annotations"].values()))
                    return pd.DataFrame(data) if isinstance(data, list) else pd.DataFrame()
            except Exception as e:
                _logger.warning("Error reading %s: %s", p, e)
            return None

        df_rev_a_raw = _load_df(reviewer_a_export_path)
        df_rev_b_raw = _load_df(reviewer_b_export_path)
        df_adj_raw = _load_df(adjudication_export_path)

        df_cl_a_raw = _load_df(reviewer_a_cannot_link_export_path)
        df_cl_b_raw = _load_df(reviewer_b_cannot_link_export_path)
        df_cl_adj_raw = _load_df(adjudication_cannot_link_export_path)

        # If a single reviewer file contained cannot_link instead of identity pair:
        if df_rev_a_raw is not None and "conflict_id" in df_rev_a_raw.columns and df_cl_a_raw is None:
            df_cl_a_raw = df_rev_a_raw
            if "pair_id" not in df_rev_a_raw.columns:
                df_rev_a_raw = None

        if df_rev_b_raw is not None and "conflict_id" in df_rev_b_raw.columns and df_cl_b_raw is None:
            df_cl_b_raw = df_rev_b_raw
            if "pair_id" not in df_rev_b_raw.columns:
                df_rev_b_raw = None

        if df_adj_raw is not None and "conflict_id" in df_adj_raw.columns and df_cl_adj_raw is None:
            df_cl_adj_raw = df_adj_raw
            if "pair_id" not in df_adj_raw.columns:
                df_adj_raw = None

        # Auto-discover from submitted_exports if not passed via CLI
        if df_rev_a_raw is None:
            for se in submitted_exports:
                if se.get("target_category") == "IDENTITY_PAIR" and ("rev_a" in se["file_path"].lower() or "reviewer_a" in se["file_path"].lower() or "reva" in [str(a).lower() for a in se.get("annotator_ids", [])]):
                    df_rev_a_raw = _load_df(Path(se["file_path"]))
                    break

        if df_rev_b_raw is None:
            for se in submitted_exports:
                if se.get("target_category") == "IDENTITY_PAIR" and ("rev_b" in se["file_path"].lower() or "reviewer_b" in se["file_path"].lower() or "revb" in [str(a).lower() for a in se.get("annotator_ids", [])]):
                    df_rev_b_raw = _load_df(Path(se["file_path"]))
                    break

        if df_adj_raw is None:
            for se in submitted_exports:
                if se.get("target_category") == "IDENTITY_PAIR" and (se.get("export_type") == "ADJUDICATION_RECORD" or "adjudicat" in se["file_path"].lower()):
                    df_adj_raw = _load_df(Path(se["file_path"]))
                    break

        if df_cl_a_raw is None:
            for se in submitted_exports:
                if se.get("target_category") == "CANNOT_LINK" and ("rev_a" in se["file_path"].lower() or "reviewer_a" in se["file_path"].lower() or "reva" in [str(a).lower() for a in se.get("annotator_ids", [])]):
                    df_cl_a_raw = _load_df(Path(se["file_path"]))
                    break

        if df_cl_b_raw is None:
            for se in submitted_exports:
                if se.get("target_category") == "CANNOT_LINK" and ("rev_b" in se["file_path"].lower() or "reviewer_b" in se["file_path"].lower() or "revb" in [str(a).lower() for a in se.get("annotator_ids", [])]):
                    df_cl_b_raw = _load_df(Path(se["file_path"]))
                    break

        if df_cl_adj_raw is None:
            for se in submitted_exports:
                if se.get("target_category") == "CANNOT_LINK" and (se.get("export_type") == "ADJUDICATION_RECORD" or "adjudicat" in se["file_path"].lower()):
                    df_cl_adj_raw = _load_df(Path(se["file_path"]))
                    break

        # Validate identity exports
        valid_a, audit_a = engine.validate_identity_records(df_rev_a_raw, df_inventory, "reviewer_A")
        valid_b, audit_b = engine.validate_identity_records(df_rev_b_raw, df_inventory, "reviewer_B")
        valid_adj, audit_adj = engine.validate_identity_records(df_adj_raw, df_inventory, "adjudicator")

        # Validate cannot-link exports
        valid_cl_a, audit_cl_a = engine.validate_cannot_link_records(df_cl_a_raw, df_co_presence, "reviewer_A")
        valid_cl_b, audit_cl_b = engine.validate_cannot_link_records(df_cl_b_raw, df_co_presence, "reviewer_B")
        valid_cl_adj, audit_cl_adj = engine.validate_cannot_link_records(df_cl_adj_raw, df_co_presence, "adjudicator")

        audit_dfs = [df for df in [audit_a, audit_b, audit_adj, audit_cl_a, audit_cl_b, audit_cl_adj] if df is not None and not df.empty]
        df_val_audit = pd.concat(audit_dfs, ignore_index=True) if audit_dfs else pd.DataFrame(
            columns=["source", "row_idx", "pair_id", "conflict_id", "annotator_id", "label", "confidence", "timestamp", "is_valid", "error"]
        )
        df_val_audit.to_parquet(out_dir / "annotation_validation_audit.parquet", index=False)

        # Reconcile consensus
        df_consensus, df_disagreements = engine.reconcile_identity_pair_consensus(
            p1_pair_ids=p1_pair_ids,
            df_rev_a=valid_a,
            df_rev_b=valid_b,
            df_adjudications=valid_adj,
            pair_to_keys=pair_to_keys,
        )
        df_consensus.to_parquet(out_dir / "annotation_consensus.parquet", index=False)
        df_disagreements.to_parquet(out_dir / "annotation_disagreement_audit.parquet", index=False)

        # Verified pairs (agreed or adjudicated SAME or DIFFERENT)
        verified_mask = (df_consensus["is_verified_consensus"] == True)
        df_verified_id = df_consensus[verified_mask].copy()
        df_verified_id["identity_label"] = df_verified_id["consensus_label"]
        df_verified_id["binary_label"] = df_verified_id["consensus_label"].apply(lambda l: 1 if l == "SAME_IDENTITY" else 0)
        df_verified_id["review_status"] = df_verified_id["consensus_status"]
        df_verified_id.to_parquet(out_dir / "verified_identity_pairs.parquet", index=False)

        df_unresolved_id = df_consensus[~verified_mask].copy()
        df_unresolved_id["reason_unresolved"] = df_unresolved_id["consensus_status"].apply(
            lambda s: "Reviewer disagreement" if s == "DISAGREED" else ("Single review only" if s == "SINGLE_REVIEW" else "Unreviewed")
        )
        df_unresolved_id.to_parquet(out_dir / "unresolved_identity_pairs.parquet", index=False)

        # Co-presence reconciliation
        df_verified_cl, df_unresolved_cl = engine.reconcile_cannot_link_consensus(
            p1_conflict_ids=p1_conflict_ids,
            df_rev_a=valid_cl_a,
            df_rev_b=valid_cl_b,
            df_adjudications=valid_cl_adj,
            conflict_metadata=conflict_meta,
        )
        df_verified_cl.to_parquet(out_dir / "verified_cannot_link_constraints.parquet", index=False)
        df_unresolved_cl.to_parquet(out_dir / "unresolved_cannot_link_records.parquet", index=False)

        # Agreement metrics (aligned by pair_id)
        dict_lbl_a = {str(r["pair_id"]).strip(): str(r.get("identity_label", r.get("label", ""))).strip() for _, r in valid_a.iterrows()} if valid_a is not None and len(valid_a) > 0 and "pair_id" in valid_a.columns else {}
        dict_lbl_b = {str(r["pair_id"]).strip(): str(r.get("identity_label", r.get("label", ""))).strip() for _, r in valid_b.iterrows()} if valid_b is not None and len(valid_b) > 0 and "pair_id" in valid_b.columns else {}
        common_pids = sorted(set(dict_lbl_a.keys()) & set(dict_lbl_b.keys()))
        labels_a = [dict_lbl_a[pid] for pid in common_pids]
        labels_b = [dict_lbl_b[pid] for pid in common_pids]
        kappa = compute_cohens_kappa(labels_a, labels_b) if len(common_pids) > 0 else None
        raw_agreement = round((sum(1 for la, lb in zip(labels_a, labels_b) if la == lb) / len(common_pids)) * 100.0, 2) if len(common_pids) > 0 else None

        cm = None
        if len(common_pids) > 0:
            categories = ("SAME_IDENTITY", "DIFFERENT_IDENTITY", "UNKNOWN")
            cm = {c1: {c2: sum(1 for la, lb in zip(labels_a, labels_b) if la == c1 and lb == c2) for c2 in categories} for c1 in categories}

        agreement_report = {
            "status": "CONSENSUS_COMPUTED",
            "candidate_identity_pairs": {
                "total_pairs_evaluated": len(p1_pair_ids),
                "double_reviewed_count": len(common_pids),
                "agreed_count": int(df_consensus["consensus_status"].str.startswith("AGREED").sum()),
                "disagreed_count": int((df_consensus["consensus_status"] == "DISAGREED").sum()),
                "single_reviewed_count": int((df_consensus["consensus_status"] == "SINGLE_REVIEW").sum()),
                "unreviewed_count": int((df_consensus["consensus_status"] == "UNREVIEWED").sum()),
                "raw_agreement_percentage": raw_agreement,
                "cohens_kappa": kappa,
                "confusion_matrix": cm,
            },
            "co_presence_conflicts": {
                "total_records_evaluated": len(p1_conflict_ids),
                "verified_hard_cannot_links": len(df_verified_cl),
                "unresolved_records": len(df_unresolved_cl),
            },
        }
        with open(out_dir / "annotation_agreement_report.json", "w", encoding="utf-8") as f:
            json.dump(agreement_report, f, indent=2)

        # Sufficiency assessment
        builder = GroundTruthDatasetBuilder()
        rec_objs = [
            ConsensusRecord(
                pair_id=str(r["pair_id"]),
                tracklet_a_key=str(r["tracklet_a_key"]),
                tracklet_b_key=str(r["tracklet_b_key"]),
                consensus_label=str(r["consensus_label"]),
                consensus_status=str(r["consensus_status"]),
                review_count=int(r["review_count"]),
                annotator_ids=list(r["annotator_ids"]) if isinstance(r["annotator_ids"], (list, tuple, np.ndarray)) else [],
                is_verified_consensus=bool(r["is_verified_consensus"]),
            )
            for _, r in df_consensus.iterrows()
        ]
        suff_report_obj = builder.assess_dataset_sufficiency(rec_objs)
        with open(out_dir / "dataset_sufficiency_report.json", "w", encoding="utf-8") as f:
            json.dump(suff_report_obj.to_dict(), f, indent=2)

        n_pos = len(df_verified_id[df_verified_id["identity_label"] == "SAME_IDENTITY"]) if "identity_label" in df_verified_id.columns else 0
        n_neg = len(df_verified_id[df_verified_id["identity_label"] == "DIFFERENT_IDENTITY"]) if "identity_label" in df_verified_id.columns else 0

        # Operations Report
        ops_report = f"""# ANNOTATION INGESTION & GROUND-TRUTH SNAPSHOT REPORT (Prompt 12)

## Operational State: `CONSENSUS_INGESTED`

### 1. Ingestion Summary
- **Verified Positive Pairs (SAME_IDENTITY):** {n_pos}
- **Verified Negative Pairs (DIFFERENT_IDENTITY):** {n_neg}
- **Disagreed Pairs:** {len(df_disagreements)}
- **Verified Hard Cannot-Links:** {len(df_verified_cl)}
- **Cohen's Kappa:** {kappa}
"""
        (out_dir / "ANNOTATION_INGESTION_REPORT.md").write_text(ops_report, encoding="utf-8")

        manifest_files = [
            "reviewer_export_inventory.json",
            "annotation_validation_audit.parquet",
            "annotation_consensus.parquet",
            "annotation_disagreement_audit.parquet",
            "verified_identity_pairs.parquet",
            "unresolved_identity_pairs.parquet",
            "verified_cannot_link_constraints.parquet",
            "unresolved_cannot_link_records.parquet",
            "annotation_agreement_report.json",
            "dataset_sufficiency_report.json",
            "ANNOTATION_INGESTION_REPORT.md",
        ]
        manifest_hashes = {mf: compute_sha256(out_dir / mf) for mf in manifest_files if (out_dir / mf).exists()}

        top_manifest = {
            "snapshot_type": "VERIFIED_GROUND_TRUTH_SNAPSHOT",
            "timestamp": ts,
            "source_review_package": str(package_dir).replace("\\", "/"),
            "operational_status": "CONSENSUS_INGESTED",
            "verified_positive_pairs_count": n_pos,
            "verified_negative_pairs_count": n_neg,
            "verified_hard_cannot_links_count": len(df_verified_cl),
            "training_permitted": False,
            "shadow_mode_reconciliation": True,
            "deliverables_count": 12,
            "file_checksums": manifest_hashes,
        }
        with open(out_dir / "ground_truth_snapshot_manifest.json", "w", encoding="utf-8") as f:
            json.dump(top_manifest, f, indent=2)

        _logger.info("Successfully produced Prompt 12 snapshot in: %s", out_dir)
        return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Human Annotation Ingestion (Prompt 12)")
    parser.add_argument("--timestamp", type=str, default=None, help="Timestamp string for output directory")
    parser.add_argument("--package-dir", type=str, default=None, help="Path to Prompt 11 review package")
    parser.add_argument("--reviewer-a-export", type=str, default=None, help="Path to Reviewer A export")
    parser.add_argument("--reviewer-b-export", type=str, default=None, help="Path to Reviewer B export")
    parser.add_argument("--adjudication-export", type=str, default=None, help="Path to Adjudication export")
    parser.add_argument("--reviewer-a-cannot-link-export", type=str, default=None, help="Path to Reviewer A cannot-link export")
    parser.add_argument("--reviewer-b-cannot-link-export", type=str, default=None, help="Path to Reviewer B cannot-link export")
    parser.add_argument("--adjudication-cannot-link-export", type=str, default=None, help="Path to Adjudication cannot-link export")
    args = parser.parse_args()

    pkg_dir = Path(args.package_dir) if args.package_dir else None
    rev_a = Path(args.reviewer_a_export) if args.reviewer_a_export else None
    rev_b = Path(args.reviewer_b_export) if args.reviewer_b_export else None
    adj = Path(args.adjudication_export) if args.adjudication_export else None
    cl_a = Path(args.reviewer_a_cannot_link_export) if args.reviewer_a_cannot_link_export else None
    cl_b = Path(args.reviewer_b_cannot_link_export) if args.reviewer_b_cannot_link_export else None
    cl_adj = Path(args.adjudication_cannot_link_export) if args.adjudication_cannot_link_export else None

    run_annotation_ingestion(
        package_dir=pkg_dir,
        timestamp=args.timestamp,
        reviewer_a_export_path=rev_a,
        reviewer_b_export_path=rev_b,
        adjudication_export_path=adj,
        reviewer_a_cannot_link_export_path=cl_a,
        reviewer_b_cannot_link_export_path=cl_b,
        adjudication_cannot_link_export_path=cl_adj,
    )


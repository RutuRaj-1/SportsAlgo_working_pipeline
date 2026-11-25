# tests/test_annotation_workflow.py
"""
Unit and Integration Tests for Human Annotation Workflow & Master Pair Inventory (Prompt 9).

Covers:
  - IdentityPairAnnotationRecord schema validation and strict non-fabrication rules.
  - Master unordered pair inventory construction across 91 tracklets (exactly 4,095 pairs).
  - Accurate partition across Batches 1, 2, 3, 4, and Co-Presence.
  - Stratified sampling reproducibility and inclusion probability preservation.
  - Prioritized template CSV export.
  - Offline workbench generation.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

from src.exp_det_track.contracts.annotation_schemas import (
    IdentityLabel,
    AnnotationConfidence,
    AnnotationReviewStatus,
    AnnotationEvidenceType,
    AnnotationPriority,
    MasterPairCategory,
    IdentityPairAnnotationRecord,
    validate_identity_annotation,
)
from src.exp_det_track.annotation.candidate_workflow import (
    CandidateAnnotationWorkflow,
    StratifiedSamplerConfig,
)
from src.exp_det_track.annotation.workbench import (
    AnnotationWorkbench,
)


def test_identity_annotation_schema_validation():
    """Verify schema validation and non-fabrication constraints."""
    # Valid record
    valid_rec = IdentityPairAnnotationRecord(
        annotation_id="annot_0001_0002_rev01_v1",
        pair_id="pair_0001_0002",
        sequence_id="test_run",
        tracklet_a_key="test_run:trk_0001",
        tracklet_b_key="test_run:trk_0002",
        annotator_id="human_reviewer_01",
        annotation_timestamp="2026-11-10T12:00:00",
        identity_label=IdentityLabel.SAME_IDENTITY,
        confidence_level=AnnotationConfidence.HIGH,
        evidence_type=AnnotationEvidenceType.JERSEY_NUMBER,
        evidence_reference="Frame 45 visible #10",
        notes="Clean frontal view of jersey",
        review_status=AnnotationReviewStatus.SINGLE_REVIEW,
    )
    is_valid, err = validate_identity_annotation(valid_rec)
    assert is_valid is True
    assert err is None

    # Empty annotator_id must fail
    invalid_annotator = IdentityPairAnnotationRecord(
        annotation_id="annot_0001_0002_rev01_v1",
        pair_id="pair_0001_0002",
        sequence_id="test_run",
        tracklet_a_key="test_run:trk_0001",
        tracklet_b_key="test_run:trk_0002",
        annotator_id="",  # Empty
        annotation_timestamp="2026-11-10T12:00:00",
        identity_label=IdentityLabel.SAME_IDENTITY,
        confidence_level=AnnotationConfidence.HIGH,
        evidence_type=AnnotationEvidenceType.JERSEY_NUMBER,
        evidence_reference="",
        notes="",
    )
    is_val, err_msg = validate_identity_annotation(invalid_annotator)
    assert is_val is False
    assert "annotator_id" in err_msg

    # Self-pair must fail
    invalid_self = IdentityPairAnnotationRecord(
        annotation_id="annot_0001_0001_rev01_v1",
        pair_id="pair_0001_0001",
        sequence_id="test_run",
        tracklet_a_key="test_run:trk_0001",
        tracklet_b_key="test_run:trk_0001",
        annotator_id="reviewer_01",
        annotation_timestamp="2026-11-10T12:00:00",
        identity_label=IdentityLabel.SAME_IDENTITY,
        confidence_level=AnnotationConfidence.HIGH,
        evidence_type=AnnotationEvidenceType.OTHER,
        evidence_reference="",
        notes="",
    )
    is_val_self, err_self = validate_identity_annotation(invalid_self)
    assert is_val_self is False
    assert "Self-pair" in err_self


def test_master_pair_inventory_construction_real_dataset():
    """Verify master unordered pair inventory on real dataset contains exactly 4,095 rows."""
    p7_path = Path("experiments/exp05-deep-eiou-reid/match_calibration_20261110_122048/candidate_semantics_audit.parquet")
    p5_path = Path("experiments/exp05-deep-eiou-reid/identity_memory_20261110_110235/tracklet_gallery_summary.parquet")

    if not p7_path.exists() or not p5_path.exists():
        pytest.skip("Required Prompt 5/7 artifacts missing")

    df_semantics = pd.read_parquet(p7_path)
    df_gallery = pd.read_parquet(p5_path)

    workflow = CandidateAnnotationWorkflow(
        sampler_config=StratifiedSamplerConfig(target_sample_size=150, random_seed=42),
    )
    records = workflow.build_master_pair_inventory(df_semantics, df_gallery)

    # Exactly 4,095 unordered pairs
    assert len(records) == 4095

    # Check unique pair IDs (no duplicate reverse orientations)
    pair_ids = [r.pair_id for r in records]
    assert len(set(pair_ids)) == 4095

    # Check partition counts
    cat_counts = {}
    for r in records:
        c = r.candidate_category.value
        cat_counts[c] = cat_counts.get(c, 0) + 1

    assert cat_counts["BATCH_1_BASELINE_ELIGIBLE"] == 834
    assert cat_counts["BATCH_2_SPEED_REVIEW"] == 240
    assert cat_counts["BATCH_3_LONG_GAP_REVIEW"] == 1690
    assert cat_counts["BATCH_4_INTERVAL_OVERLAP"] == 2
    assert cat_counts["CO_PRESENCE_RECORD"] == 1329

    # Check stratified sample on Batch 3
    b3_sampled = [
        r for r in records
        if r.candidate_category == MasterPairCategory.BATCH_3_LONG_GAP_REVIEW
        and r.annotation_priority == AnnotationPriority.PRIORITY_3_MEDIUM
    ]
    assert len(b3_sampled) == 150

    # Verify inclusion probabilities are in (0, 1]
    for r in records:
        assert 0.0 < r.inclusion_probability <= 1.0


def test_template_export_and_workbench():
    """Verify template CSV export and HTML workbench generation."""
    p7_path = Path("experiments/exp05-deep-eiou-reid/match_calibration_20261110_122048/candidate_semantics_audit.parquet")
    p5_path = Path("experiments/exp05-deep-eiou-reid/identity_memory_20261110_110235/tracklet_gallery_summary.parquet")

    if not p7_path.exists() or not p5_path.exists():
        pytest.skip("Required Prompt 5/7 artifacts missing")

    df_semantics = pd.read_parquet(p7_path)
    df_gallery = pd.read_parquet(p5_path)

    workflow = CandidateAnnotationWorkflow()
    records = workflow.build_master_pair_inventory(df_semantics, df_gallery)

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = Path(tmpdir) / "template.csv"
        df_tmpl = workflow.export_annotation_template(records, csv_path)

        # Expected prioritized rows: 834 (B1) + 240 (B2) + 150 (B3) + 2 (B4) = 1,226 rows
        assert len(df_tmpl) == 1226
        assert "annotator_id" in df_tmpl.columns
        assert "identity_label" in df_tmpl.columns
        assert "confidence_level" in df_tmpl.columns
        assert "evidence_type" in df_tmpl.columns

        html_path = Path(tmpdir) / "workbench.html"
        AnnotationWorkbench.generate_html_workbench(csv_path, html_path)
        assert html_path.exists()
        content = html_path.read_text(encoding="utf-8")
        assert "SAME_IDENTITY" in content
        assert "DIFFERENT_IDENTITY" in content
        assert "UNKNOWN" in content


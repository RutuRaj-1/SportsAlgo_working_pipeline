# tests/test_annotation_workbench.py
"""
Unit and integration tests for Hardened Offline Annotation Workbench and Packaging (Prompt 11).
"""
import json
import pandas as pd
import pytest
from pathlib import Path

from src.exp_det_track.annotation.workbench import AnnotationWorkbench
from src.exp_det_track.contracts.annotation_schemas import (
    IdentityPairAnnotationRecord,
    CannotLinkAnnotationRecord,
    IdentityLabel,
    AnnotationConfidence,
    AnnotationEvidenceType,
    AnnotationReviewStatus,
    CoPresenceLabel,
    CoPresenceReviewStatus,
    validate_identity_annotation,
    validate_cannot_link_annotation,
)


def test_workbench_html_generation(tmp_path):
    """Test generating hardened offline HTML workbench with both call signatures."""
    # Keyword signature
    html_1 = tmp_path / "wb1.html"
    res1 = AnnotationWorkbench.generate_html_workbench(output_html_path=html_1)
    assert res1.exists()

    # Positional signature (backwards compatibility)
    dummy_csv = tmp_path / "dummy.csv"
    dummy_csv.write_text("pair_id,annotator_id\n", encoding="utf-8")
    html_2 = tmp_path / "wb2.html"
    res2 = AnnotationWorkbench.generate_html_workbench(dummy_csv, html_2)
    assert res2.exists()


def test_workbench_html_content_integrity(tmp_path):
    """Verify workbench HTML contains required elements and zero external CDNs."""
    html_path = tmp_path / "workbench.html"
    AnnotationWorkbench.generate_html_workbench(output_html_path=html_path)
    content = html_path.read_text(encoding="utf-8")

    # Essential UI sections
    assert "SportsAlgo Re-ID Workbench" in content
    assert "loginModal" in content
    assert "reviewerIdInput" in content
    assert "tabCandidates" in content
    assert "tabCoPresence" in content
    assert "zoomModal" in content

    # Keyboard shortcuts
    assert "selectIdentityLabel('SAME_IDENTITY')" in content
    assert "selectIdentityLabel('DIFFERENT_IDENTITY')" in content
    assert "selectIdentityLabel('UNKNOWN')" in content
    assert "e.key === 's' || e.key === 'S'" in content
    assert "e.key === 'd' || e.key === 'D'" in content
    assert "e.key === 'u' || e.key === 'U'" in content

    # Zero external CDN links
    assert "http://" not in content or "127.0.0.1" in content
    assert "https://" not in content
    assert "cdn" not in content.lower()


def test_evidence_package_and_manifests():
    """Verify latest packaged review directory satisfies all 17 deliverables."""
    exp_dir = Path("experiments/exp05-deep-eiou-reid")
    ready_dirs = sorted(exp_dir.glob("annotation_review_ready_*"))
    if not ready_dirs:
        pytest.skip("No annotation_review_ready_* directory found")

    pkg_dir = ready_dirs[-1]

    # Required deliverables check
    assert (pkg_dir / "annotation_evidence_assets").is_dir()
    assert (pkg_dir / "identity_pair_evidence_index.parquet").exists()
    assert (pkg_dir / "co_presence_evidence_index.parquet").exists()
    assert (pkg_dir / "evidence_asset_manifest.json").exists()
    assert (pkg_dir / "evidence_missingness_audit.parquet").exists()
    assert (pkg_dir / "review_batch_manifest.json").exists()
    assert (pkg_dir / "reviewer_A_batch").is_dir()
    assert (pkg_dir / "reviewer_B_batch").is_dir()
    assert (pkg_dir / "reviewer_export_template.csv").exists()
    assert (pkg_dir / "cannot_link_reviewer_export_template.csv").exists()
    assert (pkg_dir / "annotation_workbench").is_dir()
    assert (pkg_dir / "annotation_workbench" / "workbench.html").exists()
    assert (pkg_dir / "annotation_workbench" / "workbench_data.json").exists()
    assert (pkg_dir / "annotation_operations_guide.md").exists()
    assert (pkg_dir / "reviewer_guidelines.md").exists()
    assert (pkg_dir / "visual_evidence_QA_report.md").exists()
    assert (pkg_dir / "annotation_progress_dashboard.json").exists()
    assert (pkg_dir / "ANNOTATION_OPERATIONS_REPORT.md").exists()
    assert (pkg_dir / "annotation_review_manifest.json").exists()

    # Verify 70 contact sheets rendered
    contact_sheets = list((pkg_dir / "annotation_evidence_assets" / "contact_sheets").glob("*.jpg"))
    assert len(contact_sheets) == 70


def test_reviewer_isolation_and_double_review():
    """Verify Reviewer A and Reviewer B batches are isolated with identical pairs."""
    exp_dir = Path("experiments/exp05-deep-eiou-reid")
    ready_dirs = sorted(exp_dir.glob("annotation_review_ready_*"))
    if not ready_dirs:
        pytest.skip("No annotation_review_ready_* directory found")

    pkg_dir = ready_dirs[-1]
    df_rev_a_id = pd.read_csv(pkg_dir / "reviewer_A_batch" / "identity_pair_annotation_template.csv")
    df_rev_b_id = pd.read_csv(pkg_dir / "reviewer_B_batch" / "identity_pair_annotation_template.csv")

    assert len(df_rev_a_id) == 834
    assert len(df_rev_b_id) == 834
    # Identical pairs for double review
    assert list(df_rev_a_id["pair_id"]) == list(df_rev_b_id["pair_id"])

    # Strictly empty labels (no fabrication)
    assert df_rev_a_id["identity_label"].isna().all() or (df_rev_a_id["identity_label"] == "").all()
    assert df_rev_b_id["identity_label"].isna().all() or (df_rev_b_id["identity_label"] == "").all()

    # Co-presence double review (124 pairs)
    df_rev_a_cl = pd.read_csv(pkg_dir / "reviewer_A_batch" / "cannot_link_annotation_template.csv")
    df_rev_b_cl = pd.read_csv(pkg_dir / "reviewer_B_batch" / "cannot_link_annotation_template.csv")
    assert len(df_rev_a_cl) == 124
    assert len(df_rev_b_cl) == 124
    assert list(df_rev_a_cl["conflict_id"]) == list(df_rev_b_cl["conflict_id"])


def test_zero_human_annotations_strictly_enforced():
    """Verify dashboard reports exactly zero completed human annotations."""
    exp_dir = Path("experiments/exp05-deep-eiou-reid")
    ready_dirs = sorted(exp_dir.glob("annotation_review_ready_*"))
    if not ready_dirs:
        pytest.skip("No annotation_review_ready_* directory found")

    pkg_dir = ready_dirs[-1]
    with open(pkg_dir / "annotation_progress_dashboard.json", "r", encoding="utf-8") as f:
        dash = json.load(f)

    assert dash["status"] == "READY_FOR_HUMAN_REVIEW"
    assert dash["candidate_identity_pairs"]["human_annotations_completed"] == 0
    assert dash["co_presence_conflicts"]["human_annotations_completed"] == 0
    assert dash["co_presence_conflicts"]["verified_hard_cannot_links"] == 0


def test_annotation_record_schema_validation():
    """Verify that export schemas conform to typed contracts."""
    valid_id_record = IdentityPairAnnotationRecord(
        annotation_id="ann_001",
        pair_id="pair_0001_0044",
        sequence_id="test_video",
        tracklet_a_key="test_video_tracklet_1",
        tracklet_b_key="test_video_tracklet_44",
        annotator_id="reviewer_01",
        annotation_timestamp="2026-11-10T17:00:00Z",
        identity_label=IdentityLabel.SAME_IDENTITY,
        confidence_level=AnnotationConfidence.HIGH,
        evidence_type=AnnotationEvidenceType.JERSEY_NUMBER,
        evidence_reference="Frame 45 jersey #10 clearly visible",
        notes="Same player confirmed by jersey #10 and red boots",
        review_status=AnnotationReviewStatus.SINGLE_REVIEW,
    )
    ok, err = validate_identity_annotation(valid_id_record)
    assert ok is True
    assert err is None

    # Invalid empty annotator
    invalid_record = IdentityPairAnnotationRecord(
        annotation_id="ann_002",
        pair_id="pair_0001_0044",
        sequence_id="test_video",
        tracklet_a_key="test_video_tracklet_1",
        tracklet_b_key="test_video_tracklet_44",
        annotator_id="   ",
        annotation_timestamp="2026-11-10T17:00:00Z",
        identity_label=IdentityLabel.SAME_IDENTITY,
        confidence_level=AnnotationConfidence.HIGH,
        evidence_type=AnnotationEvidenceType.JERSEY_NUMBER,
        evidence_reference="",
        notes="",
    )
    ok, err = validate_identity_annotation(invalid_record)
    assert ok is False
    assert "annotator_id must be a genuine non-empty identifier" in err


"""
tests/validation/test_validation_manifest.py

Automated regression and integrity tests for the four-experiment validation audit.
"""

from pathlib import Path
import json
import hashlib
import pytest
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

def test_input_video_hash():
    video_path = REPO_ROOT / "test_video.mp4"
    assert video_path.exists(), f"Missing input video: {video_path}"
    
    h = hashlib.sha256()
    with open(video_path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    
    expected_sha256 = "1ebf52fe617a591616f090b355fe745934a1c3eeafdf53edb5be32e0085ac335"
    assert h.hexdigest() == expected_sha256, "Input video SHA-256 mismatch!"

def test_baseline_stage9_integrity():
    baseline_path = REPO_ROOT / "output" / "test_run" / "stage_9_final.parquet"
    assert baseline_path.exists(), f"Missing baseline parquet: {baseline_path}"
    
    df = pd.read_parquet(baseline_path)
    assert len(df) == 16678, f"Expected 16,678 rows in baseline, got {len(df)}"
    assert df["track_id"].nunique() == 119, f"Expected 119 tracks, got {df['track_id'].nunique()}"
    assert int(df["is_synthetic"].sum()) == 2223, f"Expected 2,223 synthetic rows, got {df['is_synthetic'].sum()}"
    
    # Check key uniqueness
    dups = df.duplicated(subset=["frame_id", "track_id"]).sum()
    assert dups == 0, f"Found {dups} duplicate (frame_id, track_id) keys in baseline"

def test_validation_manifest_structure():
    manifest_path = REPO_ROOT / "docs" / "reports" / "validation" / "validation_manifest.json"
    assert manifest_path.exists(), f"Validation manifest missing: {manifest_path}"
    
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    assert "audit_id" in data
    assert "frozen_baseline" in data
    assert "branches" in data
    assert "experiment_runs" in data
    
    # Verify the 4 branches are registered
    expected_branches = [
        "exp/01-bytetrack-memory",
        "exp/02-botsort-swin6",
        "exp/03-ocsort-relink",
        "exp/04-quality-gated-reid"
    ]
    for b in expected_branches:
        assert b in data["branches"], f"Branch {b} missing from manifest"

def test_supporting_reports_present():
    val_dir = REPO_ROOT / "docs" / "reports" / "validation"
    expected_docs = [
        "baseline_integrity.md",
        "four_branch_comparison.md",
        "c2_diagnostics.md",
        "c4_activation_audit.md",
        "c9_results.md",
        "association_review.md",
        "overlay_review_guide.md",
        "validation_manifest.json"
    ]
    for doc in expected_docs:
        p = val_dir / doc
        assert p.exists(), f"Required supporting document missing: {p}"
        assert p.stat().st_size > 500, f"Document appears empty or truncated: {p}"

def test_validation_md_present():
    val_md = REPO_ROOT / "Validation.md"
    assert val_md.exists(), "Root Validation.md is missing!"
    assert val_md.stat().st_size > 10000, "Validation.md is too short (<10KB)"

# tests/test_annotation_evidence_extractor.py
"""
Unit and integration tests for Visual Evidence Extraction Engine (Prompt 11).
"""
import cv2
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from src.exp_det_track.annotation.evidence_extractor import (
    VisualEvidenceExtractor,
    EvidenceExtractorConfig,
    compute_sha256,
    compute_iou,
    compute_center_distance,
    resize_preserve_aspect,
    EXPECTED_VIDEO_SHA256,
)


def test_video_hash_verification():
    """Verify source video SHA-256 matches frozen baseline."""
    video_path = Path("test_video.mp4")
    if not video_path.exists():
        pytest.skip("test_video.mp4 not found on disk")
    h = compute_sha256(video_path)
    assert h == EXPECTED_VIDEO_SHA256
    extractor = VisualEvidenceExtractor(EvidenceExtractorConfig(video_path=video_path))
    assert extractor.verified_video_hash == EXPECTED_VIDEO_SHA256


def test_resize_preserve_aspect():
    """Test aspect-ratio preserving letterboxed resize function."""
    # Tall skinny crop
    tall_crop = np.full((300, 100, 3), 150, dtype=np.uint8)
    res_tall = resize_preserve_aspect(tall_crop, target_w=128, target_h=384)
    assert res_tall.shape == (384, 128, 3)

    # Wide squat crop
    wide_crop = np.full((80, 240, 3), 200, dtype=np.uint8)
    res_wide = resize_preserve_aspect(wide_crop, target_w=128, target_h=384)
    assert res_wide.shape == (384, 128, 3)

    # Empty crop
    empty_crop = np.zeros((0, 0, 3), dtype=np.uint8)
    res_empty = resize_preserve_aspect(empty_crop, target_w=128, target_h=384)
    assert res_empty.shape == (384, 128, 3)
    assert np.all(res_empty == 0)


def test_compute_iou_and_distance():
    """Test bounding box IoU and Euclidean center distance calculation."""
    box1 = (10.0, 10.0, 50.0, 50.0)  # Center (30, 30), Area 1600
    box2 = (30.0, 30.0, 70.0, 70.0)  # Center (50, 50), Area 1600
    # Intersection: (30, 30) to (50, 50) -> w=20, h=20, area=400
    # Union: 1600 + 1600 - 400 = 2800 -> IoU = 400 / 2800 = 1/7 ~= 0.142857
    iou = compute_iou(box1, box2)
    assert iou == pytest.approx(1.0 / 7.0, rel=1e-4)

    dist = compute_center_distance(box1, box2)
    # dx = 20, dy = 20 -> sqrt(800) ~= 28.2843
    assert dist == pytest.approx(np.sqrt(800.0), rel=1e-4)

    # Disjoint boxes
    box3 = (100.0, 100.0, 120.0, 120.0)
    assert compute_iou(box1, box3) == 0.0


def test_select_tracklet_key_observations():
    """Test observation selection for rich and short tracklets."""
    extractor = VisualEvidenceExtractor()

    # Case 1: Short tracklet (2 observations) -> returns only those without artificial padding
    short_obs = [
        {"frame_id": 10, "box": (0, 0, 10, 10), "conf": 0.8},
        {"frame_id": 11, "box": (1, 1, 11, 11), "conf": 0.9},
    ]
    sel_short = extractor.select_tracklet_key_observations(short_obs)
    assert len(sel_short) == 2

    # Case 2: Long tracklet (20 observations) with best exemplar specified
    long_obs = [{"frame_id": i * 5, "box": (i, i, i + 10, i + 20), "conf": 0.85} for i in range(20)]
    sel_long = extractor.select_tracklet_key_observations(long_obs, best_exemplar_frame_id=35)
    # Selected should include first (0), last (95), best exemplar (35), and intermediate percentiles
    sel_frames = [o["frame_id"] for o in sel_long]
    assert 0 in sel_frames
    assert 95 in sel_frames
    assert 35 in sel_frames
    # Chronological ordering preserved
    assert sel_frames == sorted(sel_frames)


def test_extract_crop_bounding_box_clipping():
    """Test extraction of crops with boundary clipping and padding."""
    extractor = VisualEvidenceExtractor()
    frame = np.full((100, 200, 3), 128, dtype=np.uint8)

    # Box partially outside frame
    box = (-10.0, -5.0, 50.0, 80.0)
    crop, meta = extractor.extract_crop(frame, box, padding_ratio=0.10)
    assert crop is not None
    assert crop.shape == (384, 128, 3)
    assert meta["padded_box"][0] == 0  # clipped to left edge
    assert meta["padded_box"][1] == 0  # clipped to top edge

    # Box too small -> returns None
    small_box = (10.0, 10.0, 12.0, 12.0)
    crop_small, meta_small = extractor.extract_crop(frame, small_box)
    assert crop_small is None
    assert meta_small.get("error") == "box_too_small"


def test_render_tracklet_overlay():
    """Test non-destructive tracklet bounding-box overlay rendering."""
    extractor = VisualEvidenceExtractor()
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    box = (20.0, 30.0, 80.0, 150.0)

    overlay = extractor.render_tracklet_overlay(
        frame=frame,
        box=box,
        tracklet_id=42,
        frame_id=105,
        conf=0.92,
        color=(255, 200, 0),
        role_label="Tracklet",
    )
    assert overlay.shape == frame.shape
    # Frame itself remains unmodified
    assert np.all(frame == 0)
    # Overlay has non-zero pixels where rectangle/text was drawn
    assert np.any(overlay > 0)


def test_render_shared_co_presence_overlay():
    """Test dual-box overlay for simultaneous co-presence observations."""
    extractor = VisualEvidenceExtractor()
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    box_a = (20.0, 30.0, 80.0, 150.0)
    box_b = (70.0, 40.0, 130.0, 160.0)

    overlay = extractor.render_shared_co_presence_overlay(
        frame=frame,
        box_a=box_a,
        box_b=box_b,
        tracklet_id_a=5,
        tracklet_id_b=7,
        frame_id=204,
        conf_a=0.88,
        conf_b=0.91,
        iou=0.15,
        dist_px=45.2,
        conflict_id="COPRESENCE_0005_AND_0007",
    )
    assert overlay.shape == frame.shape
    assert np.any(overlay > 0)


def test_render_contact_sheet(tmp_path):
    """Test rendering of comparison contact sheet."""
    extractor = VisualEvidenceExtractor()
    crop1 = np.full((384, 128, 3), 100, dtype=np.uint8)
    crop2 = np.full((384, 128, 3), 150, dtype=np.uint8)

    crops_a = [(crop1, "F10 (0.85)"), (crop1, "F20 (0.90)")]
    crops_b = [(crop2, "F40 (0.88)"), (crop2, "F50 (0.92)")]

    out_file = tmp_path / "test_sheet.jpg"
    success = extractor.render_contact_sheet(
        title="TEST SHEET",
        subtitle="Test subtitle",
        crops_a=crops_a,
        crops_b=crops_b,
        output_path=out_file,
    )
    assert success is True
    assert out_file.exists()
    img = cv2.imread(str(out_file))
    assert img is not None
    assert img.shape[0] > 384
    assert img.shape[1] > 128


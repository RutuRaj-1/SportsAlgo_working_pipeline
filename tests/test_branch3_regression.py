# tests/test_branch3_regression.py
"""
Comprehensive regression test suite for SportsAlgo Branch 3:
- Candidate checkpoint registry preservation & full hash verification
- Safe checkpoint configuration
- Embedding key alignment and dimensions
- C3 runner behavior (appearance-assisted vs explicit motion-only loud fail)
- Renderer path resolution and manifest validation
"""
from __future__ import annotations

import hashlib
import json
import pytest
from pathlib import Path
import pandas as pd

from src.config import (
    REID_WEIGHT_REGISTRY,
    REID_BACKEND_WEIGHT,
    REID_SWIN_BACKENDS,
    REID_BPBREID_SWIN6_CANDIDATE_PATH,
    REID_BPBREID_SWIN6_CANDIDATE_SIZE,
    REID_BPBREID_SWIN6_CANDIDATE_SHA256,
)
from src.exp_det_track.stage_2b_embed import _sha256_full, _verify_size_sha
from src.exp_det_track.render_overlay import _resolve_parquet
import scripts.run_c3_experiment as c3_runner

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_candidate_checkpoint_registry_integrity():
    """Verify candidate checkpoint registry entry exists without altering original registry entries."""
    # 1. Original entries remain intact
    assert "prtreid" in REID_WEIGHT_REGISTRY
    assert "bpbreid_swin6_from_test2" in REID_WEIGHT_REGISTRY
    assert REID_WEIGHT_REGISTRY["prtreid"]["size"] == 396287605
    assert REID_WEIGHT_REGISTRY["bpbreid_swin6_from_test2"]["size"] == 1064155593
    assert REID_WEIGHT_REGISTRY["bpbreid_swin6_from_test2"]["sha256_head"] == "cd35ec475d54ea68"

    # 2. Candidate entry is distinct and explicitly configured
    assert "bpbreid_swin6_candidate" in REID_WEIGHT_REGISTRY
    cand_reg = REID_WEIGHT_REGISTRY["bpbreid_swin6_candidate"]
    assert cand_reg["size"] == 1064198809
    assert cand_reg["sha256_head"] == "ed8820feda35323a"
    assert cand_reg["sha256_full"] == "ed8820feda35323a45b06dc905d210e1a6e048075b0206217d987465633902b0"

    # 3. Mappings
    assert REID_BACKEND_WEIGHT["bpbreid_swin6_candidate"] == "bpbreid_swin6_candidate"
    assert "bpbreid_swin6_candidate" in REID_SWIN_BACKENDS


def test_candidate_checkpoint_file_on_disk():
    """Verify candidate checkpoint exists on disk and matches exact SHA-256."""
    ckpt_path = _REPO_ROOT / REID_BPBREID_SWIN6_CANDIDATE_PATH
    assert ckpt_path.exists(), f"Candidate checkpoint missing at {ckpt_path}"
    assert ckpt_path.stat().st_size == REID_BPBREID_SWIN6_CANDIDATE_SIZE
    computed_sha = _sha256_full(ckpt_path)
    assert computed_sha == REID_BPBREID_SWIN6_CANDIDATE_SHA256


def test_verify_size_sha_full_hash_validation(tmp_path):
    """Test that _verify_size_sha enforces full 64-char hash when provided."""
    dummy_file = tmp_path / "test_weight.pth"
    dummy_file.write_bytes(b"dummy weight data for testing")
    dummy_size = dummy_file.stat().st_size
    dummy_sha_full = hashlib.sha256(b"dummy weight data for testing").hexdigest()
    dummy_sha_head = dummy_sha_full[:16]

    # Passing correct size and full sha -> succeeds
    _verify_size_sha(dummy_file, dummy_size, dummy_sha_head, dummy_sha_full)

    # Passing wrong full sha -> raises RuntimeError
    with pytest.raises(RuntimeError) as exc_info:
        _verify_size_sha(dummy_file, dummy_size, dummy_sha_head, "0" * 64)
    assert "sha256 full mismatch" in str(exc_info.value)


def test_stage_2b_extracted_embeddings_contract():
    """Verify extracted stage_2b embeddings contract and key alignment."""
    emb_path = _REPO_ROOT / "data" / "experiments" / "c3_swin6_test1" / "pipeline" / "stage_2b_embeddings.parquet"
    nms_path = _REPO_ROOT / "data" / "experiments" / "exp_test_local" / "pipeline" / "stage_2_nms_detections.parquet"

    assert emb_path.exists(), "Extracted embeddings file missing"
    assert nms_path.exists(), "NMS detections file missing"

    df_emb = pd.read_parquet(emb_path)
    df_nms = pd.read_parquet(nms_path)
    kept_nms = df_nms[df_nms["nms_kept"] == True]

    # Row count matches kept detections
    assert len(df_emb) == len(kept_nms)

    # Key bijection & exact alignment
    nms_keys = list(zip(kept_nms["frame_id"].astype(int), kept_nms["det_idx"].astype(int)))
    emb_keys = list(zip(df_emb["frame_id"].astype(int), df_emb["det_idx"].astype(int)))
    assert nms_keys == emb_keys
    assert len(set(emb_keys)) == len(emb_keys)

    # Dimensions
    valid = df_emb[df_emb["embed_valid"]]
    assert len(valid) > 0
    assert len(valid["embedding"].iloc[0]) == 3072
    assert len(valid["part_visibility"].iloc[0]) == 6


def test_c3_b_missing_embeddings_fails_loudly(tmp_path):
    """Test that C3-B fails loudly if embeddings are missing and motion_only is False."""
    fake_video = tmp_path / "test.mp4"
    fake_video.write_bytes(b"fake video")
    nonexistent_emb = tmp_path / "nonexistent_emb.parquet"

    with pytest.raises(FileNotFoundError) as exc_info:
        c3_runner.run_variant(
            variant="C3-B",
            video_path=fake_video,
            swin6_relink=True,
            embeddings_path=nonexistent_emb,
            output_dir=tmp_path / "c3b_fail_test",
            motion_only=False,
        )
    assert "Swin6 embeddings not found" in str(exc_info.value)


def test_c3_b_manifest_appearance_verified():
    """Test that recent genuine C3-B run wrote a manifest with OFFLINE_APPEARANCE_VERIFIED."""
    experiments_dir = Path(r"C:\Users\bhome\OneDrive\Desktop\SportsAlgo\experiments\c3-ocsort-relink")
    try:
        if not experiments_dir.exists():
            pytest.skip("External c3-ocsort-relink experiment directory not found")
        c3b_dirs = sorted([d for d in experiments_dir.glob("C3-B_swin6_*") if (d / "tracking_overlay.mp4").exists()])
    except (PermissionError, OSError):
        pytest.skip("Permission denied or external directory not accessible in sandbox")
    if not c3b_dirs:
        pytest.skip("No C3-B_swin6 run directories with rendered overlay found")

    latest_dir = c3b_dirs[-1]
    manifest_path = latest_dir / "manifest.json"
    assert manifest_path.exists()

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    assert manifest["variant"] == "C3-B"
    assert manifest["appearance_assisted"] is True
    assert manifest["run_classification"] == "OFFLINE_APPEARANCE_VERIFIED"
    assert manifest["swin6_checkpoint_sha256"] == "ed8820feda35323a45b06dc905d210e1a6e048075b0206217d987465633902b0"
    assert manifest["embeddings_sha256"] == "44e0360cf86276d1656249769091f9bea6131655b01980492a82a928d4f0e117"
    assert manifest["overlay_rendering"]["rendered"] is True
    assert (latest_dir / "tracking_overlay.mp4").exists()

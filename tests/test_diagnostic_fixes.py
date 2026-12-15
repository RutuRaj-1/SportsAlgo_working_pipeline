"""
Diagnostic Fix Verification Suite:
- Model registry path resolution & SHA-256 verification without silent substitution
- System capabilities effective_runtime, pipeline_selections & RTX 4060 8GB low-VRAM profile
- Analysis summary runtime_checkpoints provenance from effective_config / pipeline_manifest
- Canonical player mapping states (TRACKLET_INDEX_UNINITIALIZED, EVIDENCE_UNAVAILABLE, ROSTER_EMPTY, NO_CANONICAL_ASSIGNMENTS, READY)
- API 404 / 409 error handling and evidence initialization (including zero-eligible-evidence handling & Stage 2b hash check)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from src.identity import RosterManager
from src.identity.evidence_contracts import (
    EVIDENCE_MANIFEST,
    EvidenceManifest,
    EvidencePolicy,
    EvidenceSample,
    EvidenceSources,
    TrackletEvidence,
)
from src.identity.evidence_provenance import artifact_hash
from src.pipeline.feature_space import swin6_preprocessing
from src.pipeline.job_config import HardwareProfile, detect_hardware_profile
from src.pipeline import model_registry
from src.storage import LocalStorageService, reset_local_store_cache
from src.storage.schemas import JobStatus


def _write_test_video(video_path: Path, frames: int = 10, fps: float = 30.0) -> str:
    video_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (320, 240))
    for i in range(frames):
        frame = np.full((240, 320, 3), 60 + i * 10, dtype=np.uint8)
        cv2.rectangle(frame, (80, 40), (150, 200), (0, 200, 120), -1)
        writer.write(frame)
    writer.release()
    assert video_path.exists() and video_path.stat().st_size > 0
    return hashlib.sha256(video_path.read_bytes()).hexdigest()


def _unit_parts(val: float) -> np.ndarray:
    vec = np.zeros((6, 512), dtype=np.float32)
    vec[:, 0] = val
    vec[:, 1] = 1.0 - abs(val) * 0.5
    norms = np.linalg.norm(vec, axis=1, keepdims=True)
    return (vec / np.maximum(norms, 1e-12)).astype(np.float32)


def _setup_job_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    with_tracklets_index: bool = True,
    with_evidence: bool = True,
    with_roster_player: bool = True,
    zero_eligible_evidence: bool = False,
) -> Dict[str, Any]:
    store = LocalStorageService(tmp_path / "store")
    monkeypatch.setenv("SPORTSALGO_DATA_ROOT", str(store.root))
    reset_local_store_cache()

    match = store.create_match(
        name="Night Jersey Video Analysis Trial 3",
        match_date="2026-12-09",
        venue="Floodlit Pitch",
        team_a="Team A Yellow",
        team_b="Team B Black",
        competition_format="League",
        player_identification_conditions="Standard Jerseys",
        jersey_number_visibility="Visible",
        roster_available=with_roster_player,
        has_reference_images=False,
    )
    mid = match.match_id

    vid_dir = store.safe_resolve(Path("matches") / mid / "input" / "video")
    vid_path = vid_dir / "original_video.mp4"
    vid_sha = _write_test_video(vid_path, frames=10, fps=30.0)
    (vid_dir / "video_metadata.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "match_id": mid,
                "original_filename": "original_video.mp4",
                "stored_filename": "original_video.mp4",
                "relative_path": f"matches/{mid}/input/video/original_video.mp4",
                "file_size_bytes": vid_path.stat().st_size,
                "sha256": vid_sha,
                "duration_s": 10.0 / 30.0,
                "fps": 30.0,
                "frame_count": 10,
                "width": 320,
                "height": 240,
                "probing_status": "ok",
                "uploaded_at": "2026-12-09T10:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    job = store.create_job(
        mid,
        pipeline_id="deep_eiou_swin6",
        pipeline_name="Deep-EIoU + Swin6 BPBReID",
        configuration={"reid_backend": "bpbreid_swin6_candidate"},
        job_type="cv_pipeline",
        status=JobStatus.COMPLETED,
        current_stage="Completed",
    )
    jid = job.job_id
    out_dir = store.get_job_output_dir(mid, jid)
    id_dir = out_dir / "identity"
    out_dir.mkdir(parents=True, exist_ok=True)
    id_dir.mkdir(parents=True, exist_ok=True)

    reid_sha = "c" * 64
    det_sha = "d" * 64
    s9_rows = []
    s2b_rows = []
    for track_id, frames in [(101, [1, 2, 3]), (102, [5, 6, 7])]:
        for idx, fid in enumerate(frames):
            det_idx = track_id * 100 + idx
            s9_rows.append(
                {
                    "frame_id": fid,
                    "track_id": track_id,
                    "src_det_idx": det_idx,
                    "x1": 70.0,
                    "y1": 40.0,
                    "x2": 140.0,
                    "y2": 200.0,
                    "conf": 0.92,
                    "box_source": "original",
                    "is_synthetic": False,
                    "track_confidence": 0.9,
                }
            )
            emb = _unit_parts(0.8 if track_id == 101 else 0.78).reshape(-1)
            vis = np.ones(6, dtype=np.float32)
            s2b_rows.append(
                {
                    "frame_id": fid,
                    "det_idx": det_idx,
                    "embed_valid": False if zero_eligible_evidence else True,
                    "embed_skip_reason": "low_res" if zero_eligible_evidence else "",
                    "crop_h": 15 if zero_eligible_evidence else 160,
                    "embedding": np.zeros(6 * 512, dtype=np.float32) if zero_eligible_evidence else emb,
                    "part_visibility": np.zeros(6, dtype=np.float32) if zero_eligible_evidence else vis,
                }
            )

    s9_path = out_dir / "stage_9_final.parquet"
    s2b_path = out_dir / "stage_2b_embeddings.parquet"
    pd.DataFrame(s9_rows).to_parquet(s9_path, index=False)
    s2b_table = pa.Table.from_pandas(pd.DataFrame(s2b_rows), preserve_index=False).replace_schema_metadata(
        {
            b"sportsalgo.feature_space": json.dumps(swin6_preprocessing(384, 128, False)).encode(),
            b"sportsalgo.backend": b"bpbreid_swin6_candidate",
            b"sportsalgo.checkpoint_sha256": reid_sha.encode(),
        }
    )
    pq.write_table(s2b_table, s2b_path)
    s9_sha = artifact_hash(s9_path)
    s2b_sha = artifact_hash(s2b_path)

    (out_dir / "effective_config.json").write_text(
        json.dumps(
            {
                "config_version": "1.0.0",
                "pipeline_id": "deep_eiou_swin6",
                "match_id": mid,
                "hardware_profile": "local_8gb_cuda",
                "detector_backend": "ultralytics",
                "detector_model_path": "Video Testing (Yolo Versions)/Models/YOLO26m/yolo26m.pt",
                "detector_sha256": det_sha,
                "reid_backend": "bpbreid_swin6_candidate",
                "reid_model_path": "models/reid/swin6_from_test2_220294995.pth.tar",
                "reid_sha256": reid_sha,
                "source_video_sha256": vid_sha,
                "identification_profile": {"condition": "Standard Jerseys"},
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "pipeline_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "match_id": mid,
                "job_id": jid,
                "source_video_sha256": vid_sha,
                "hardware_profile": "local_8gb_cuda",
                "detector_model_path": "Video Testing (Yolo Versions)/Models/YOLO26m/yolo26m.pt",
                "detector_sha256": det_sha,
                "reid_backend": "bpbreid_swin6_candidate",
                "reid_model_path": "models/reid/swin6_from_test2_220294995.pth.tar",
                "reid_sha256": reid_sha,
                "artifacts": [
                    {"relative_path": "stage_9_final.parquet", "sha256": s9_sha},
                    {"relative_path": "stage_2b_embeddings.parquet", "sha256": s2b_sha},
                ],
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "tracking_metrics.json").write_text(
        json.dumps(
            {
                "detection": {"stage_2_nms_kept_detections": len(s9_rows)},
                "reid_swin6": {
                    "valid_embeddings": 0 if zero_eligible_evidence else len(s9_rows),
                    "invalid_or_skipped": len(s9_rows) if zero_eligible_evidence else 0,
                    "coverage_pct": 0.0 if zero_eligible_evidence else 100.0,
                },
                "summary": {
                    "final_track_count": 2,
                    "final_mean_track_length_frames": 3.0,
                },
            }
        ),
        encoding="utf-8",
    )

    if with_tracklets_index:
        (id_dir / "tracklets_index.json").write_text(
            json.dumps(
                {
                    "schema_version": "1.0.0",
                    "match_id": mid,
                    "job_id": jid,
                    "fps_verified": 30.0,
                    "source_video_sha256": vid_sha,
                    "stage_9_sha256": s9_sha,
                    "stage_2b_sha256": s2b_sha,
                    "tracklet_count": 2,
                    "tracklets": [
                        {
                            "tracklet_id": "trk_0101",
                            "original_track_id": 101,
                            "source_stage": "stage_9",
                            "sample_detection_refs": [{"frame_id": 1, "det_idx": 10100}],
                            "first_frame": 1,
                            "last_frame": 3,
                            "first_timestamp_s": 0.033,
                            "last_timestamp_s": 0.1,
                            "fps_verified": 30.0,
                            "unique_observed_frames": 3,
                            "observation_count": 3,
                            "genuine_observation_count": 3,
                            "synthetic_observation_count": 0,
                            "span_frames": 3,
                            "observed_duration_s": 0.1,
                            "first_to_last_span_s": 0.067,
                            "internal_gap_count": 0,
                            "total_gap_frames": 0,
                            "gap_intervals": [],
                            "bbox_stats": {"mean_width_px": 70.0, "mean_height_px": 160.0, "min_height_px": 160.0, "max_height_px": 160.0, "mean_area_px2": 11200.0},
                            "embedding_provenance": {
                                "valid_embedding_count": 0 if zero_eligible_evidence else 3,
                                "total_genuine_observations": 3,
                                "embedding_coverage_ratio": 0.0 if zero_eligible_evidence else 1.0,
                                "appearance_status": "UNAVAILABLE" if zero_eligible_evidence else "STRONG",
                                "visibility_mask_all_zero_warning": zero_eligible_evidence,
                            },
                            "crops": [],
                        },
                        {
                            "tracklet_id": "trk_0102",
                            "original_track_id": 102,
                            "source_stage": "stage_9",
                            "sample_detection_refs": [{"frame_id": 5, "det_idx": 10200}],
                            "first_frame": 5,
                            "last_frame": 7,
                            "first_timestamp_s": 0.167,
                            "last_timestamp_s": 0.233,
                            "fps_verified": 30.0,
                            "unique_observed_frames": 3,
                            "observation_count": 3,
                            "genuine_observation_count": 3,
                            "synthetic_observation_count": 0,
                            "span_frames": 3,
                            "observed_duration_s": 0.1,
                            "first_to_last_span_s": 0.067,
                            "internal_gap_count": 0,
                            "total_gap_frames": 0,
                            "gap_intervals": [],
                            "bbox_stats": {"mean_width_px": 70.0, "mean_height_px": 160.0, "min_height_px": 160.0, "max_height_px": 160.0, "mean_area_px2": 11200.0},
                            "embedding_provenance": {
                                "valid_embedding_count": 0 if zero_eligible_evidence else 3,
                                "total_genuine_observations": 3,
                                "embedding_coverage_ratio": 0.0 if zero_eligible_evidence else 1.0,
                                "appearance_status": "UNAVAILABLE" if zero_eligible_evidence else "STRONG",
                                "visibility_mask_all_zero_warning": zero_eligible_evidence,
                            },
                            "crops": [],
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )

    if with_evidence:
        tmp_crop = np.full((120, 60, 3), 180, dtype=np.uint8)
        ok_enc, buf = cv2.imencode(".jpg", tmp_crop)
        assert ok_enc
        crop_bytes = buf.tobytes()
        crop_sha = hashlib.sha256(crop_bytes).hexdigest()
        crop_rel = f"tracklets/trk_0101/crops/{crop_sha}/early.jpg"
        crop_abs = id_dir / crop_rel
        crop_abs.parent.mkdir(parents=True, exist_ok=True)
        crop_abs.write_bytes(crop_bytes)
        ev_path = out_dir / EVIDENCE_MANIFEST
        ev_path.parent.mkdir(parents=True, exist_ok=True)
        ev_manifest = EvidenceManifest(
            match_id=mid,
            job_id=jid,
            sampling_seconds=0.1,
            extraction_seconds=0.1,
            sources=EvidenceSources(
                source_video_sha256=vid_sha,
                stage_9_sha256=s9_sha,
                stage_2b_sha256=s2b_sha,
                swin6_checkpoint_sha256=reid_sha,
                feature_provenance_status="VERIFIED",
            ),
            policy=EvidencePolicy(max_crops_per_track=5, min_frame_separation=5),
            tracklets=[
                TrackletEvidence(
                    tracklet_id="trk_0101",
                    source_track_id=101,
                    evidence_status="READY",
                    crop_count=1,
                    rejected_observation_counts={},
                    samples=[
                        EvidenceSample(
                            sample_id="trk_0101_early_1",
                            tracklet_id="trk_0101",
                            frame_id=1,
                            timestamp_seconds=0.033,
                            timestamp_source="decoder_pts",
                            bbox=(70.0, 40.0, 140.0, 200.0),
                            src_det_idx=10100,
                            source_track_id=101,
                            crop_relative_path=crop_rel,
                            crop_sha256=crop_sha,
                            file_size_bytes=crop_abs.stat().st_size,
                            crop_width=60,
                            crop_height=120,
                            stored_width=60,
                            stored_height=120,
                            detector_confidence=0.92,
                            bbox_height=160.0,
                            sharpness_measure=200.0,
                            visibility_mask_status="AVAILABLE",
                            slot="early",
                            selection_reason="TEMPORAL_REGION",
                        )
                    ],
                )
            ],
            tracklet_count=1,
            candidates_examined=3,
            crop_count=1,
            crop_size_bytes=crop_abs.stat().st_size,
            rejected_observation_counts={},
        )
        ev_path.write_text(ev_manifest.model_dump_json(indent=2), encoding="utf-8")

    roster_mgr = RosterManager(store)
    player = None
    if with_roster_player:
        roster = roster_mgr.get_roster(mid)
        team_a = next(t for t in roster.teams if t.side == "team_a")
        player = roster_mgr.create_player(
            mid,
            team_id=team_a.team_id,
            player_name="Arjun Verma",
            jersey_number="10",
        )

    return {"store": store, "match_id": mid, "job_id": jid, "player": player, "s2b_path": s2b_path, "s9_path": s9_path}


def test_model_registry_resolution_and_no_silent_substitution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(model_registry, "REPO_ROOT", tmp_path)
    det_dir = tmp_path / "models"
    det_dir.mkdir(parents=True, exist_ok=True)
    det_path = det_dir / "detector.pt"
    det_path.write_bytes(b"YOLO_WEIGHTS_BYTES")

    resolved = model_registry.resolve_verified_detector("models/detector.pt")
    assert resolved["relative_path"] == "models/detector.pt"
    assert resolved["valid_nonzero"] is True
    assert len(resolved["sha256"]) == 64

    # Must reject outside-repo path escape and missing checkpoints loudly
    with pytest.raises(ValueError, match="escapes repository root"):
        model_registry.resolve_verified_detector(str(tmp_path.parent / "outside.pt"))

    with pytest.raises(FileNotFoundError):
        model_registry.resolve_verified_detector("models/does_not_exist.pt")

    with pytest.raises(FileNotFoundError):
        model_registry.resolve_verified_reid("bpbreid_swin6_from_test2")

    det_list = model_registry.enumerate_detector_checkpoints(include_sha256=True)
    reid_list = model_registry.enumerate_reid_checkpoints(include_sha256=True)
    assert any(d["relative_path"] == "models/detector.pt" for d in det_list)
    missing_reid = next(r for r in reid_list if r["backend"] == "bpbreid_swin6_from_test2")
    assert missing_reid["exists"] is False


def test_rtx_4060_low_vram_profile_and_capabilities_endpoint(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import torch

    store = LocalStorageService(tmp_path / "store")
    monkeypatch.setenv("SPORTSALGO_DATA_ROOT", str(store.root))
    reset_local_store_cache()

    class _FakeProps:
        total_memory = 8 * (1024**3)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx=0: "NVIDIA GeForce RTX 4060 Laptop GPU")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx=0: _FakeProps())

    fake_profile = detect_hardware_profile()
    assert isinstance(fake_profile, HardwareProfile)
    assert fake_profile.profile_label == "local_8gb_cuda"
    assert fake_profile.vram_cap_gb == 7.5
    assert fake_profile.vram_safety_margin_gb == 0.75
    assert fake_profile.detect_batch_size == 4
    assert fake_profile.reid_batch_size == 16
    assert fake_profile.reid_use_fp16 is True
    assert fake_profile.concurrent_tracker_passes is False

    from src.server import app

    client = TestClient(app)
    resp = client.get("/api/system/capabilities")
    assert resp.status_code == 200
    body = resp.json()

    assert body["hardware"]["profile_label"] == "local_8gb_cuda"
    assert body["hardware"]["effective_vram_cap_gb"] == 7.5
    assert body["hardware"]["effective_vram_safety_margin_gb"] == 0.75
    assert body["hardware"]["configured_vram_cap_gb"] == 40.0
    assert body["configured_defaults"]["active_for_web_jobs"] is False
    assert "effective_runtime" in body
    assert body["effective_runtime"]["reid_use_fp16"] is True
    assert body["effective_runtime"]["concurrent_tracker_passes"] is False
    assert any(p["pipeline_id"] == "deep_eiou_swin6" for p in body["pipeline_selections"])


def test_canonical_mapping_states_404_409_and_multi_tracklet_grouping(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from src.server import app

    client = TestClient(app)

    # 1. Missing match or job -> 404
    _ = _setup_job_store(tmp_path, monkeypatch, with_tracklets_index=False, with_evidence=False, with_roster_player=False)
    assert client.get("/api/matches/missing_match/canonical-players").status_code == 404

    # 2. Uninitialized tracklets index -> TRACKLET_INDEX_UNINITIALIZED
    ws_uninit = _setup_job_store(tmp_path / "u", monkeypatch, with_tracklets_index=False, with_evidence=False, with_roster_player=False)
    res_u = client.get(f"/api/matches/{ws_uninit['match_id']}/canonical-players?job_id={ws_uninit['job_id']}").json()
    assert res_u["canonical_state"] == "TRACKLET_INDEX_UNINITIALIZED"
    assert res_u["initialized"] is False
    assert res_u["evidence_available"] is False

    # 3. Tracklets index initialized (e.g. job_66c2fc24), missing evidence manifest & empty roster -> EVIDENCE_UNAVAILABLE + roster_empty=True
    ws_ev = _setup_job_store(tmp_path / "e", monkeypatch, with_tracklets_index=True, with_evidence=False, with_roster_player=False)
    res_e = client.get(f"/api/matches/{ws_ev['match_id']}/canonical-players?job_id={ws_ev['job_id']}").json()
    assert res_e["canonical_state"] == "EVIDENCE_UNAVAILABLE"
    assert res_e["initialized"] is True
    assert res_e["evidence_available"] is False
    assert res_e["roster_empty"] is True
    trk_e = client.get(f"/api/matches/{ws_ev['match_id']}/tracklets?job_id={ws_ev['job_id']}&assigned_status=unassigned").json()
    assert trk_e["total"] == 2
    assert trk_e["evidence_available"] is False

    # 4. Analysis summary exposes completed job runtime checkpoints cleanly
    an_e = client.get(f"/api/matches/{ws_ev['match_id']}/analysis?job_id={ws_ev['job_id']}").json()
    assert an_e["runtime_checkpoints"]["detector_model_path"] == "Video Testing (Yolo Versions)/Models/YOLO26m/yolo26m.pt"
    assert an_e["runtime_checkpoints"]["reid_model_path"] == "models/reid/swin6_from_test2_220294995.pth.tar"
    assert an_e["runtime_checkpoints"]["hardware_profile"] == "local_8gb_cuda"

    # 5. Evidence initialized, roster empty -> ROSTER_EMPTY + 404 when assigning nonexistent roster player
    ws_re = _setup_job_store(tmp_path / "r", monkeypatch, with_tracklets_index=True, with_evidence=True, with_roster_player=False)
    res_re = client.get(f"/api/matches/{ws_re['match_id']}/canonical-players?job_id={ws_re['job_id']}").json()
    assert res_re["canonical_state"] == "ROSTER_EMPTY"
    assert res_re["evidence_available"] is True
    assert res_re["roster_empty"] is True
    assert client.post(
        f"/api/matches/{ws_re['match_id']}/reviews",
        json={"track_id": 101, "job_id": ws_re["job_id"], "action": "manual_assign", "assigned_player_id": "plr_fake"},
    ).status_code == 404

    # 6. Populated roster -> NO_CANONICAL_ASSIGNMENTS -> READY with multiple tracklets under 1 player
    ws_ok = _setup_job_store(tmp_path / "ok", monkeypatch, with_tracklets_index=True, with_evidence=True, with_roster_player=True)
    mid_ok, jid_ok = ws_ok["match_id"], ws_ok["job_id"]
    pid_ok = ws_ok["player"]["player"]["player_id"]
    res_no = client.get(f"/api/matches/{mid_ok}/canonical-players?job_id={jid_ok}").json()
    assert res_no["canonical_state"] == "NO_CANONICAL_ASSIGNMENTS"

    assert client.post(
        f"/api/matches/{mid_ok}/reviews",
        json={"track_id": 101, "job_id": jid_ok, "action": "manual_assign", "assigned_player_id": pid_ok, "reviewer": "Coach"},
    ).status_code == 200
    assert client.post(
        f"/api/matches/{mid_ok}/reviews",
        json={"track_id": 102, "job_id": jid_ok, "action": "manual_assign", "assigned_player_id": pid_ok, "reviewer": "Coach"},
    ).status_code == 200

    res_ready = client.get(f"/api/matches/{mid_ok}/canonical-players?job_id={jid_ok}").json()
    assert res_ready["canonical_state"] == "READY"
    assert res_ready["summary"]["unique_verified_canonical_players"] == 1
    assert res_ready["summary"]["verified_mapped_tracklets"] == 2
    assert res_ready["players"][0]["associated_original_track_ids"] == [101, 102]

    # Rejecting a tracklet-player association triggers 409 Conflict if manual_assign is retried without reassign
    assert client.post(
        f"/api/matches/{mid_ok}/reviews",
        json={"track_id": 102, "job_id": jid_ok, "action": "reject", "assigned_player_id": pid_ok, "reviewer": "Coach"},
    ).status_code == 200
    assert client.post(
        f"/api/matches/{mid_ok}/reviews",
        json={"track_id": 102, "job_id": jid_ok, "action": "manual_assign", "assigned_player_id": pid_ok, "reviewer": "Coach"},
    ).status_code == 409


def test_identity_generate_handles_zero_eligible_evidence_and_hash_mismatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from src.server import app

    client = TestClient(app)

    # Zero-eligible observations -> honest READY manifest with 0 eligible samples and NO fabricated crops
    ws_zero = _setup_job_store(
        tmp_path / "z",
        monkeypatch,
        with_tracklets_index=False,
        with_evidence=False,
        with_roster_player=False,
        zero_eligible_evidence=True,
    )
    gen_res = client.post(
        f"/api/matches/{ws_zero['match_id']}/identity/generate",
        json={"job_id": ws_zero["job_id"], "extract_crops": True, "sync": True},
    )
    assert gen_res.status_code == 200, gen_res.text
    payload = gen_res.json()
    assert payload["tracklets_index"]["tracklet_count"] == 2
    assert payload["manifest"]["counts"]["crops_extracted"] == 0
    assert payload["manifest"]["evidence_sampling"]["rejected_observation_counts"]

    # Tampering pipeline_manifest stage_2b sha256 -> explicit failure (never silent hash bypass)
    out_dir = ws_zero["store"].get_job_output_dir(ws_zero["match_id"], ws_zero["job_id"])
    pm = json.loads((out_dir / "pipeline_manifest.json").read_text(encoding="utf-8"))
    for art in pm["artifacts"]:
        if art["relative_path"] == "stage_2b_embeddings.parquet":
            art["sha256"] = "0" * 64
    (out_dir / "pipeline_manifest.json").write_text(json.dumps(pm), encoding="utf-8")

    tamper_res = client.post(
        f"/api/matches/{ws_zero['match_id']}/identity/generate",
        json={"job_id": ws_zero["job_id"], "extract_crops": True, "sync": True},
    )
    assert tamper_res.status_code in (400, 409, 500)

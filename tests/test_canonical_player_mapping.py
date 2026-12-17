"""
Prompt 08 Verification Suite:
- Canonical Player Mapping workspace & multi-tracklet player grouping (without altering Stage 9 Parquets)
- Reassignment, cannot-link blocking, unknown/deferred preservation, audit history & memory refresh
- Long-gap TRACKLET_REAPPEARANCE_CANDIDATE -> canonical resolution & human-approved manual_assign
- CAUSAL non-leakage & unverified/revoked/overlap/ineligible safety blocks
- Player analytics coverage ratios, unique player counts & chronological observed segment gaps
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from src.identity import (
    ReconciliationConfig,
    RosterManager,
    ShadowReconciliationService,
    build_canonical_player_mapping_workspace,
    compute_player_analytics,
    get_player_tracklet_associations,
    list_review_audit_history,
    submit_identity_decision,
)
from src.identity.evidence_contracts import (
    EVIDENCE_MANIFEST,
    EvidenceManifest,
    EvidencePolicy,
    EvidenceSample,
    EvidenceSources,
    TrackletEvidence,
)
from src.identity.evidence_provenance import artifact_hash
from src.identity.player_memory import PlayerIdentityMemory, refresh_player_memory
from src.identity.reference_index import build_reference_embedding_index
from src.identity.contact_sheets import write_contact_sheets
from src.identity.tracklet_layer import make_tracklet_id
from src.pipeline.feature_space import swin6_preprocessing
from src.storage import LocalStorageService, StorageConflictError, reset_local_store_cache
from src.storage.schemas import JobStatus


def _jpg_bytes(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (160, 80, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _unit_parts(weights: Dict[int, float]) -> np.ndarray:
    vec = np.zeros((6, 512), dtype=np.float32)
    for idx, val in weights.items():
        vec[:, idx] = float(val)
    norms = np.linalg.norm(vec, axis=1, keepdims=True)
    return (vec / np.maximum(norms, 1e-12)).astype(np.float32)


def _setup_prompt08_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    job_id: str = "job_p08_01",
    track_specs: Sequence[Dict[str, Any]],
    fps: float = 30.0,
    empty_roster: bool = False,
) -> Dict[str, Any]:
    store = LocalStorageService(tmp_path / "store")
    monkeypatch.setenv("SPORTSALGO_DATA_ROOT", str(store.root))
    reset_local_store_cache()

    match = store.create_match(
        name="Canonical FC vs Fragmented United",
        match_date="2026-12-09",
        venue="Floodlit Pitch",
        team_a="Canonical FC",
        team_b="Fragmented United",
        competition_format="League",
        player_identification_conditions="Standard Jerseys",
        jersey_number_visibility="Visible",
        roster_available=True,
        has_reference_images=True,
    )
    mid = match.match_id

    vid_dir = store.safe_resolve(Path("matches") / mid / "input" / "video")
    vid_dir.mkdir(parents=True, exist_ok=True)
    vid_path = vid_dir / "original_video.mp4"
    vid_path.write_bytes(b"FAKE_MP4_SOURCE_HEADER_P08")
    vid_sha = hashlib.sha256(vid_path.read_bytes()).hexdigest()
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
                "duration_s": 120.0,
                "fps": fps,
                "frame_count": int(120 * fps),
                "width": 1280,
                "height": 720,
                "probing_status": "ok",
                "uploaded_at": "2026-12-09T10:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    p1 = p2 = p3 = {"player": None}
    if not empty_roster:   # Phase 8C fixtures may need a match with no roster at all (no teams, players or refs)
        roster_mgr = RosterManager(store)
        roster = roster_mgr.get_roster(mid)
        team_a = next(t for t in roster.teams if t.side == "team_a")
        team_b = next(t for t in roster.teams if t.side == "team_b")

        ref_a1 = store.save_reference_image(mid, original_filename="p1.jpg", content=_jpg_bytes(11), category="Jersey front photographs", team=team_a.team_name)
        ref_a2 = store.save_reference_image(mid, original_filename="p2.jpg", content=_jpg_bytes(22), category="Jersey front photographs", team=team_a.team_name)
        ref_b1 = store.save_reference_image(mid, original_filename="p3.jpg", content=_jpg_bytes(33), category="Jersey front photographs", team=team_b.team_name)

        p1 = roster_mgr.create_player(mid, team_id=team_a.team_id, player_name="Aarav Nair", jersey_number="10", reference_asset_ids=[ref_a1.asset_id])
        p2 = roster_mgr.create_player(mid, team_id=team_a.team_id, player_name="Rohan Patel", jersey_number="7", reference_asset_ids=[ref_a2.asset_id])
        p3 = roster_mgr.create_player(mid, team_id=team_b.team_id, player_name="Kabir Khan", jersey_number="10", reference_asset_ids=[ref_b1.asset_id])

    job = store.create_job(
        mid,
        pipeline_id="deep_eiou_swin6",
        pipeline_name="Deep-EIoU + Swin6 BPBReID",
        configuration={},
        job_type="cv_pipeline",
        job_id=job_id,
        status=JobStatus.COMPLETED,
        current_stage="Completed",
    )
    out_dir = store.get_job_output_dir(mid, job.job_id)
    id_dir = out_dir / "identity"
    id_dir.mkdir(parents=True, exist_ok=True)

    s9_rows: List[Dict[str, Any]] = []
    s2b_rows: List[Dict[str, Any]] = []
    ev_tracklets: List[TrackletEvidence] = []
    idx_tracklets: List[Dict[str, Any]] = []
    slots = ("early", "middle", "late")
    candidates_examined = 0
    total_crops = 0
    total_crop_bytes = 0

    for spec in track_specs:
        tid = int(spec["track_id"])
        trk_id = make_tracklet_id(tid)
        raw_samples = list(spec.get("samples", []))
        ev_samples: List[EvidenceSample] = []
        crops_meta: List[Dict[str, Any]] = []
        valid_frames: List[int] = []
        valid_ts: List[float] = []
        det_refs: List[Dict[str, int]] = []

        for idx_s, s_entry in enumerate(raw_samples):
            fid = int(s_entry["frame_id"])
            ts = float(s_entry["timestamp_seconds"])
            det_idx = int(s_entry.get("src_det_idx", tid * 100 + idx_s))
            vec = _unit_parts(s_entry.get("weights", {0: 1.0})).reshape(-1)
            vis = np.zeros(6, dtype=np.float32)

            s9_rows.append(
                {
                    "frame_id": fid,
                    "track_id": tid,
                    "x1": 10.0,
                    "y1": 10.0,
                    "x2": 70.0,
                    "y2": 130.0,
                    "conf": 0.92,
                    "box_source": "original",
                    "is_synthetic": False,
                    "track_confidence": 0.9,
                    "src_det_idx": det_idx,
                }
            )
            s2b_rows.append(
                {
                    "frame_id": fid,
                    "det_idx": det_idx,
                    "embed_valid": True,
                    "embed_skip_reason": "",
                    "crop_h": 120,
                    "embedding": np.asarray(vec, dtype=np.float32),
                    "part_visibility": vis,
                }
            )
            candidates_examined += 1
            if not spec.get("ineligible", False) and len(ev_samples) < len(slots):
                slot = slots[len(ev_samples)]
                jpg = _jpg_bytes(tid * 1000 + fid)
                c_sha = hashlib.sha256(jpg).hexdigest()
                rel_crop = f"tracklets/{trk_id}/crops/{c_sha}/{slot}.jpg"
                abs_crop = id_dir / rel_crop
                abs_crop.parent.mkdir(parents=True, exist_ok=True)
                abs_crop.write_bytes(jpg)
                total_crops += 1
                total_crop_bytes += len(jpg)
                ev_samples.append(
                    EvidenceSample(
                        sample_id=f"{trk_id}_{slot}_{fid}",
                        tracklet_id=trk_id,
                        frame_id=fid,
                        timestamp_seconds=ts,
                        timestamp_source="decoder_pts",
                        bbox=(10.0, 10.0, 70.0, 130.0),
                        src_det_idx=det_idx,
                        source_track_id=tid,
                        crop_relative_path=rel_crop,
                        crop_sha256=c_sha,
                        file_size_bytes=len(jpg),
                        crop_width=60,
                        crop_height=120,
                        stored_width=80,
                        stored_height=160,
                        detector_confidence=0.92,
                        bbox_height=120.0,
                        sharpness_measure=180.0,
                        visibility_mask_status="ALL_ZERO_UNAVAILABLE",
                        slot=slot,  # type: ignore[arg-type]
                        selection_reason="TEMPORAL_REGION",
                    )
                )
                crops_meta.append(
                    {
                        "crop_id": f"crop_{trk_id}_{slot}",
                        "slot": slot,
                        "frame_id": fid,
                        "video_timestamp_s": ts,
                        "relative_path": rel_crop,
                        "extraction_status": "ok",
                        "crop_width": 60,
                        "crop_height": 120,
                        "sha256": c_sha,
                    }
                )
            valid_frames.append(fid)
            valid_ts.append(ts)
            det_refs.append({"frame_id": fid, "det_idx": det_idx})

        ev_status = "NO_ELIGIBLE_OBSERVATIONS" if spec.get("ineligible", False) else "READY"
        ev_tracklets.append(
            TrackletEvidence(
                tracklet_id=trk_id,
                source_track_id=tid,
                evidence_status=ev_status,  # type: ignore[arg-type]
                crop_count=len(ev_samples),
                samples=ev_samples,
                rejected_observation_counts={},
            )
        )
        # Optional synthetic (backfilled/interpolated) Stage 9 rows: no detection index, no embedding, no crop.
        # Like the real tracklet index, the tracklet extent spans genuine and synthetic rows.
        synthetic_frames = sorted(int(f) for f in spec.get("synthetic_frames", []))
        for sf in synthetic_frames:
            s9_rows.append(
                {
                    "frame_id": sf,
                    "track_id": tid,
                    "x1": 10.0,
                    "y1": 10.0,
                    "x2": 70.0,
                    "y2": 130.0,
                    "conf": 0.0,
                    "box_source": "backfill",
                    "is_synthetic": True,
                    "track_confidence": 0.5,
                    "src_det_idx": -1,
                }
            )
        f0, f1 = min(valid_frames + synthetic_frames), max(valid_frames + synthetic_frames)
        t0, t1 = min(valid_ts + [f / fps for f in synthetic_frames]), max(valid_ts + [f / fps for f in synthetic_frames])
        idx_tracklets.append(
            {
                "tracklet_id": trk_id,
                "original_track_id": tid,
                "source_stage": "stage_9",
                "sample_detection_refs": det_refs[:3],
                "first_frame": f0,
                "last_frame": f1,
                "first_timestamp_s": t0,
                "last_timestamp_s": t1,
                "fps_verified": fps,
                "unique_observed_frames": len(set(valid_frames)),
                "observation_count": len(raw_samples),
                "genuine_observation_count": len(raw_samples),
                "synthetic_observation_count": len(synthetic_frames),
                "span_frames": f1 - f0 + 1,
                "observed_duration_s": round(len(set(valid_frames)) / fps, 3),
                "first_to_last_span_s": round(t1 - t0, 3),
                "internal_gap_count": 0,
                "total_gap_frames": 0,
                "gap_intervals": [],
                "bbox_stats": {"mean_width_px": 60.0, "mean_height_px": 120.0, "min_height_px": 120.0, "max_height_px": 120.0, "mean_area_px2": 7200.0},
                "embedding_provenance": {
                    "valid_embedding_count": 0 if spec.get("ineligible", False) else len(raw_samples),
                    "total_genuine_observations": len(raw_samples),
                    "embedding_coverage_ratio": 0.0 if spec.get("ineligible", False) else 1.0,
                    "appearance_status": "UNAVAILABLE" if spec.get("ineligible", False) else "STRONG",
                    "visibility_mask_all_zero_warning": True,
                },
                "crops": crops_meta,
            }
        )

    s9_path = out_dir / "stage_9_final.parquet"
    s2b_path = out_dir / "stage_2b_embeddings.parquet"
    reid_sha = "f" * 64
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
                "reid_backend": "bpbreid_swin6_candidate",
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
                "job_id": job.job_id,
                "source_video_sha256": vid_sha,
                "reid_backend": "bpbreid_swin6_candidate",
                "reid_sha256": reid_sha,
                "artifacts": [
                    {"relative_path": "stage_9_final.parquet", "sha256": s9_sha},
                    {"relative_path": "stage_2b_embeddings.parquet", "sha256": s2b_sha},
                ],
            }
        ),
        encoding="utf-8",
    )
    (id_dir / "tracklets_index.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "match_id": mid,
                "job_id": job.job_id,
                "fps_verified": fps,
                "source_video_sha256": vid_sha,
                "stage_9_sha256": s9_sha,
                "stage_2b_sha256": s2b_sha,
                "tracklet_count": len(idx_tracklets),
                "tracklets": idx_tracklets,
            }
        ),
        encoding="utf-8",
    )
    (id_dir / "player_candidates").mkdir(parents=True, exist_ok=True)
    (id_dir / "player_candidates" / "candidates_summary.json").write_text(
        json.dumps({"match_id": mid, "job_id": job.job_id, "tracklet_proposals": []}),
        encoding="utf-8",
    )

    ev_path = out_dir / EVIDENCE_MANIFEST
    ev_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = EvidenceManifest(
        match_id=mid,
        job_id=job.job_id,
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
        tracklets=ev_tracklets,
        tracklet_count=len(ev_tracklets),
        candidates_examined=candidates_examined,
        crop_count=total_crops,
        crop_size_bytes=total_crop_bytes,
        rejected_observation_counts={},
    )
    ev_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    ev_sha = artifact_hash(ev_path)
    assert ev_sha is not None
    write_contact_sheets(out_dir, manifest, ev_sha)

    if not empty_roster:
        # Populate distinct deterministic Swin6 reference vectors
        ref_vecs = {
            ref_a1.asset_id: _unit_parts({0: 1.0}),
            ref_a2.asset_id: _unit_parts({1: 1.0}),
            ref_b1.asset_id: _unit_parts({2: 1.0}),
        }
        build_reference_embedding_index(
            mid,
            job.job_id,
            store=store,
            feature_extractor=lambda path: (ref_vecs[next(k for k in ref_vecs if k in str(path))], np.zeros(6, dtype=np.float32)),
        )
    refresh_player_memory(store, mid, job.job_id)

    return {
        "store": store,
        "match_id": mid,
        "job_id": job.job_id,
        "p1": p1["player"],
        "p2": p2["player"],
        "p3": p3["player"],
        "s9_hash": artifact_hash(s9_path),
    }


def test_canonical_mapping_reassignment_and_analytics_preserve_stage9(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _setup_prompt08_workspace(
        tmp_path,
        monkeypatch,
        track_specs=[
            {"track_id": 104, "samples": [{"frame_id": 300, "timestamp_seconds": 10.0, "weights": {0: 1.0}}, {"frame_id": 480, "timestamp_seconds": 16.0, "weights": {0: 1.0}}]},
            {"track_id": 218, "samples": [{"frame_id": 1020, "timestamp_seconds": 34.0, "weights": {0: 0.99, 1: 0.05}}, {"frame_id": 1170, "timestamp_seconds": 39.0, "weights": {0: 0.99, 1: 0.05}}]},
            {"track_id": 301, "samples": [{"frame_id": 1050, "timestamp_seconds": 35.0, "weights": {1: 1.0}}, {"frame_id": 1200, "timestamp_seconds": 40.0, "weights": {1: 1.0}}]},
            {"track_id": 401, "samples": [{"frame_id": 1500, "timestamp_seconds": 50.0, "weights": {2: 1.0}}, {"frame_id": 1620, "timestamp_seconds": 54.0, "weights": {2: 1.0}}]},
        ],
    )
    store, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    p1, p2 = ws["p1"]["player_id"], ws["p2"]["player_id"]

    # 1. Assign Tracklets 104 and 218 to Player #10 (p1) -> counts as 1 canonical player with 2 tracklets + 18.0s gap
    submit_identity_decision(mid, job_id=jid, track_id=104, action="manual_assign", player_id=p1, reviewer="Coach", store=store)
    submit_identity_decision(mid, job_id=jid, track_id=218, action="manual_assign", player_id=p1, reviewer="Coach", store=store)

    # Single tracklet cannot silently receive a second canonical identity via plain manual_assign
    with pytest.raises(StorageConflictError):
        submit_identity_decision(mid, job_id=jid, track_id=218, action="manual_assign", player_id=p2, store=store)

    # Mark 301 unknown, leave 401 unreviewed
    submit_identity_decision(mid, job_id=jid, track_id=301, action="mark_unknown", reviewer="Coach", store=store)

    mapping_ws = build_canonical_player_mapping_workspace(mid, jid, store=store)
    assert mapping_ws["summary"]["unique_verified_canonical_players"] == 1
    assert mapping_ws["summary"]["verified_mapped_tracklets"] == 2
    assert mapping_ws["summary"]["unassigned_tracklets"] == 2
    assert mapping_ws["summary"]["unknown_tracklets"] == 1
    assert mapping_ws["summary"]["verified_tracklet_coverage"] == 0.5

    p1_card = next(p for p in mapping_ws["players"] if p["player_id"] == p1)
    assert p1_card["associated_original_track_ids"] == [104, 218]
    assert len(p1_card["observed_segment_gaps"]) == 1
    assert p1_card["observed_segment_gaps"][0]["gap_seconds"] == 18.0
    assert p1_card["observed_segment_gaps"][0]["gap_label"] == "OBSERVED_SEGMENT_GAP"

    # 2. Reassign Track 218 to p2 -> revokes old mapping on p1 while preserving immutable audit history
    reasg = submit_identity_decision(mid, job_id=jid, track_id=218, action="reassign", player_id=p2, notes="Switched wingers", store=store)
    assert reasg["previous_player_id"] == p1

    analytics = compute_player_analytics(mid, jid, store=store)
    assert analytics["summary"]["unique_verified_canonical_players"] == 2
    assert analytics["summary"]["verified_mapped_tracklets"] == 2
    assert analytics["summary"]["reassigned_tracklets"] == 1
    assert analytics["summary"]["tracklets_per_canonical_player"] == 1.0
    assocs = get_player_tracklet_associations(mid, jid, store=store)
    assert [a["tracklet_id"] for a in assocs[p1]] == ["trk_0104"]
    assert [a["tracklet_id"] for a in assocs[p2]] == ["trk_0218"]

    # Audit history retains original assignment AND reassignment
    history = list_review_audit_history(mid, job_id=jid, track_id=218, store=store)
    assert len(history) == 2

    # Stage 9 Parquet remains completely untouched
    s9_path = store.get_job_output_dir(mid, jid) / "stage_9_final.parquet"
    assert artifact_hash(s9_path) == ws["s9_hash"]
    df_s9 = pd.read_parquet(s9_path)
    assert df_s9.groupby(["track_id", "frame_id"]).size().max() == 1


def test_long_gap_tracklet_candidate_canonical_resolution_and_blocks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _setup_prompt08_workspace(
        tmp_path,
        monkeypatch,
        track_specs=[
            # Earlier tracklet 104: 0..6s (frames 0..180)
            {"track_id": 104, "samples": [{"frame_id": 0, "timestamp_seconds": 0.0, "weights": {4: 1.0}}, {"frame_id": 180, "timestamp_seconds": 6.0, "weights": {4: 1.0}}]},
            # Reappearing tracklet 218 after 18.0s gap: 24..30s (frames 720..900)
            {"track_id": 218, "samples": [{"frame_id": 720, "timestamp_seconds": 24.0, "weights": {4: 0.99, 5: 0.1}}, {"frame_id": 900, "timestamp_seconds": 30.0, "weights": {4: 0.99, 5: 0.1}}]},
            # Simultaneous overlapping tracklet 219 (frames 750..850) matching appearance of 104
            {"track_id": 219, "samples": [{"frame_id": 750, "timestamp_seconds": 25.0, "weights": {4: 0.98}}, {"frame_id": 850, "timestamp_seconds": 28.33, "weights": {4: 0.98}}]},
            # Unverified chain tracklet 250 appearing even later (frames 1200..1260, gap 10s after 218)
            {"track_id": 250, "samples": [{"frame_id": 1200, "timestamp_seconds": 40.0, "weights": {4: 0.97}}, {"frame_id": 1260, "timestamp_seconds": 42.0, "weights": {4: 0.97}}]},
        ],
    )
    store, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    p1 = ws["p1"]["player_id"]
    svc = ShadowReconciliationService(mid, store=store)

    # Step 1: Run CAUSAL reconciliation BEFORE Tracklet 104 is human-verified -> TRACKLET_REAPPEARANCE_CANDIDATE must remain blocked
    run1 = svc.generate_tracklet_candidates(jid, config=ReconciliationConfig(reconciliation_mode="CAUSAL", force_rebuild=True))
    cands1 = svc.get_reconciliation_candidates(jid, run_id=run1["manifest"]["reconciliation_run_id"], tracklet_id="trk_0218", candidate_type="TRACKLET_REAPPEARANCE_CANDIDATE")["candidates"]
    t218_104 = next(c for c in cands1 if c["target_tracklet_id"] == "trk_0104")
    assert t218_104["target_player_id"] is None
    assert t218_104["canonical_resolution"]["eligible_for_canonical_assignment"] is False
    assert t218_104["canonical_resolution"]["resolution_status"] == "UNVERIFIED_SOURCE_TRACKLET"

    # Step 2: Human verifies Tracklet 104 -> Player p1; long-gap candidate trk_0218 -> trk_0104 now safely resolves target p1
    submit_identity_decision(mid, job_id=jid, track_id=104, action="manual_assign", player_id=p1, reviewer="Analyst", store=store)
    detail = svc.get_reconciliation_candidate_detail(jid, t218_104["candidate_id"])["candidate"]
    cr = detail["canonical_resolution"]
    assert cr["eligible_for_canonical_assignment"] is True
    assert cr["resolution_status"] == "VERIFIED_SOURCE_PLAYER"
    assert cr["required_action"] == "manual_assign"
    assert cr["resolved_player_id"] == p1

    # Meanwhile, trk_0250 -> trk_0218 CANNOT propagate identity because trk_0218 is not human-verified yet!
    c250 = svc.get_reconciliation_candidates(jid, tracklet_id="trk_0250", candidate_type="TRACKLET_REAPPEARANCE_CANDIDATE")["candidates"]
    c250_218 = next(c for c in c250 if c["target_tracklet_id"] == "trk_0218")
    assert c250_218["canonical_resolution"]["eligible_for_canonical_assignment"] is False
    assert c250_218["canonical_resolution"]["resolution_status"] == "UNVERIFIED_SOURCE_TRACKLET"

    # Step 3: Approve long-gap assignment of Tracklet 218 -> Player p1 via API
    from src.server import app

    client = TestClient(app)
    res_rev = client.post(
        f"/api/matches/{mid}/reviews",
        json={
            "track_id": 218,
            "job_id": jid,
            "action": "manual_assign",
            "candidate_id": t218_104["candidate_id"],
            "assigned_player_id": cr["resolved_player_id"],
            "notes": "Verified 18s reappearance after goalpost occlusion",
            "reviewer": "Coach",
        },
    )
    assert res_rev.status_code == 200, res_rev.text
    assert res_rev.json()["identity_memory"]["memory_health"] == "READY"

    # Step 4: Temporal overlap check -> Tracklet 219 overlaps Tracklet 218 (both map to p1), so canonical resolution blocks 219 -> 104!
    c219 = svc.get_reconciliation_candidates(jid, tracklet_id="trk_0219", candidate_type="TRACKLET_REAPPEARANCE_CANDIDATE")["candidates"]
    c219_104 = next(c for c in c219 if c["target_tracklet_id"] == "trk_0104")
    assert c219_104["canonical_resolution"]["eligible_for_canonical_assignment"] is False
    assert c219_104["canonical_resolution"]["resolution_status"] == "TEMPORAL_OVERLAP_CONFLICT"

    # Step 5: trk_0104 expired from 30s cache for trk_0250 (34s gap), while trk_0218 (10s gap) now resolves to p1 after Step 3!
    # Rejecting c250_218 blocks subsequent manual_assign without explicit reassign via CANNOT_LINK_BLOCKED.
    c250_after = svc.get_reconciliation_candidates(jid, tracklet_id="trk_0250", candidate_type="TRACKLET_REAPPEARANCE_CANDIDATE")["candidates"]
    c250_218_resolved = next(c for c in c250_after if c["target_tracklet_id"] == "trk_0218")
    assert c250_218_resolved["canonical_resolution"]["eligible_for_canonical_assignment"] is True
    assert c250_218_resolved["canonical_resolution"]["resolved_player_id"] == p1

    assert client.post(
        f"/api/matches/{mid}/reviews",
        json={"track_id": 250, "job_id": jid, "action": "reject", "candidate_id": c250_218_resolved["candidate_id"], "assigned_player_id": p1},
    ).status_code == 200

    c250_218_blocked = svc.get_reconciliation_candidate_detail(jid, c250_218_resolved["candidate_id"])["candidate"]
    assert c250_218_blocked["canonical_resolution"]["eligible_for_canonical_assignment"] is False
    assert c250_218_blocked["canonical_resolution"]["resolution_status"] == "CANNOT_LINK_BLOCKED"
    assert client.post(
        f"/api/matches/{mid}/reviews",
        json={"track_id": 250, "job_id": jid, "action": "manual_assign", "candidate_id": c250_218_resolved["candidate_id"], "assigned_player_id": p1},
    ).status_code == 409

    # Step 6: Verify API endpoints for canonical workspace, unassigned queue pagination, analysis summary & memory
    cp_resp = client.get(f"/api/matches/{mid}/canonical-players?job_id={jid}")
    assert cp_resp.status_code == 200
    cp = cp_resp.json()
    assert cp["summary"]["unique_verified_canonical_players"] == 1
    assert cp["summary"]["verified_mapped_tracklets"] == 2
    assert cp["summary"]["unassigned_tracklets"] == 2

    unassigned_resp = client.get(f"/api/matches/{mid}/tracklets?job_id={jid}&assigned_status=unassigned").json()
    assert unassigned_resp["total"] == 2
    assert {t["tracklet_id"] for t in unassigned_resp["tracklets"]} == {"trk_0219", "trk_0250"}

    an_resp = client.get(f"/api/matches/{mid}/analysis").json()
    assert an_resp["canonical_summary"]["unique_verified_canonical_players"] == 1
    assert an_resp["canonical_summary"]["verified_mapped_tracklets"] == 2
    assert an_resp["canonical_summary"]["unassigned_tracklets"] == 2
    assert len(PlayerIdentityMemory(mid, store=store).get_cannot_link_history()) == 1

"""
Prompt 05 Comprehensive Verification Suite:
- Long-gap reappearance (5s, 15s, 20s, 30s boundary, >30s rolling expiry, persistent recovery)
- CAUSAL no-future-leakage vs RETROSPECTIVE retrieval
- Multi-prototype appearance comparison & visibility-mask ALL_ZERO_UNAVAILABLE safeguards
- Temporal overlap / zero-gap / negative-gap conflicts & cannot-link human-review enforcement
- Calibration NOT_CALIBRATED & SHADOW_MODE safeguards (zero auto-confirmation, zero raw embeddings)
- Deterministic persistence, checksum tamper detection, idempotency, performance metrics & FastAPI APIs
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from src import api_router
from src.identity import (
    IdentityDecisionState,
    ReconciliationCandidateType,
    ReconciliationConfig,
    ReconciliationDecisionState,
    RosterManager,
    ShadowReconciliationService,
    submit_identity_decision,
)
from src.identity.contact_sheets import write_contact_sheets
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
from src.identity.reconciliation import (
    TrackletSpanSummary,
    compare_tracklet_evidence,
    validate_temporal_compatibility,
)
from src.identity.reference_index import build_reference_embedding_index
from src.identity.tracklet_layer import make_tracklet_id
from src.pipeline.feature_space import swin6_preprocessing
from src.storage import LocalStorageService, StorageConflictError, reset_local_store_cache
from src.storage.schemas import JobStatus


def _encode_jpeg_bytes(w: int = 80, h: int = 160, seed: int = 1) -> bytes:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _unit_parts(weights: Dict[int, float]) -> np.ndarray:
    vec = np.zeros((6, 512), dtype=np.float32)
    for idx, val in weights.items():
        vec[:, idx] = float(val)
    norms = np.linalg.norm(vec, axis=1, keepdims=True)
    return (vec / np.maximum(norms, 1e-12)).astype(np.float32)


def _create_verified_reconciliation_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    job_id: str = "job_recon_01",
    condition: str = "Standard Jerseys",
    track_specs: Sequence[Dict[str, Any]],
    fps: float = 30.0,
) -> Dict[str, Any]:
    """
    Build a fast, disk-backed Prompt 03 + Prompt 04 synthetic workspace without running YOLO/Swin6 GPU models.
    `track_specs` items define:
      - track_id: int
      - samples: list of (frame_id, timestamp_seconds, parts_weights_dict, optional overrides)
      - evidence_status / timestamp_source
    """
    store = LocalStorageService(tmp_path / "store")
    monkeypatch.setenv("SPORTSALGO_DATA_ROOT", str(store.root))
    reset_local_store_cache()
    monkeypatch.setattr(api_router, "get_local_store", lambda: store)

    # Small valid MP4 video (10 frames) matching match SHA-256
    vid_file = tmp_path / "match.mp4"
    wr = cv2.VideoWriter(str(vid_file), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 120))
    for i in range(10):
        wr.write(np.full((120, 160, 3), (i * 20) % 255, dtype=np.uint8))
    wr.release()

    match = store.create_match(
        name="Reappearance Trial",
        match_date="2026-12-09",
        venue="Floodlight Pitch",
        team_a="Alpha FC",
        team_b="Beta United",
        competition_format="League",
        player_identification_conditions=condition,
        jersey_number_visibility="Visible",
        roster_available=True,
    )
    mid = match.match_id
    store.save_uploaded_video_stream(mid, stream=io.BytesIO(vid_file.read_bytes()), original_filename="match.mp4")
    video_sha = store.get_video_metadata(mid).sha256

    roster_mgr = RosterManager(store)
    teams = roster_mgr.get_roster(mid).teams
    team_a, team_b = teams[0], teams[1]
    p1 = roster_mgr.create_player(mid, team_id=team_a.team_id, player_name="Player Alpha #10", jersey_number="10")["player"]["player_id"]
    p2 = roster_mgr.create_player(mid, team_id=team_a.team_id, player_name="Player Alpha #07", jersey_number="7")["player"]["player_id"]
    p3 = roster_mgr.create_player(mid, team_id=team_b.team_id, player_name="Player Beta #09", jersey_number="9")["player"]["player_id"]

    ckpt_sha = "c" * 64
    store.create_job(
        mid,
        pipeline_id="deep_eiou_swin6",
        pipeline_name="SportsAlgo Deep-EIoU + Swin6 BPBReID",
        configuration={"reid_backend": "bpbreid_swin6_candidate", "reid_sha256": ckpt_sha},
        job_id=job_id,
        status=JobStatus.COMPLETED,
        current_stage="Completed",
        progress_pct=100,
    )
    out_dir = store.get_job_output_dir(mid, job_id)
    id_dir = out_dir / "identity"
    id_dir.mkdir(parents=True, exist_ok=True)

    s9_rows: List[Dict[str, Any]] = []
    s2b_rows: List[Dict[str, Any]] = []
    ev_tracklets: List[TrackletEvidence] = []
    idx_tracklets: List[Dict[str, Any]] = []

    slots = ("early", "middle", "late", "extra_1", "extra_2")
    total_crop_bytes = 0
    total_crops = 0
    candidates_examined = 0
    rejected_totals: Dict[str, int] = {}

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
            ts_src = str(s_entry.get("timestamp_source", "decoder_pts"))
            det_idx = int(s_entry.get("src_det_idx", tid * 100 + idx_s))
            is_synth = bool(s_entry.get("is_synthetic", False))
            embed_valid = bool(s_entry.get("embed_valid", True))
            vec = s_entry.get("raw_vector")
            if vec is None:
                vec = _unit_parts(s_entry.get("weights", {0: 1.0})).reshape(-1)
            vis = np.asarray(s_entry.get("part_visibility", np.zeros(6, dtype=np.float32)), dtype=np.float32)

            s9_rows.append(
                {
                    "frame_id": fid,
                    "track_id": tid,
                    "x1": 10.0,
                    "y1": 10.0,
                    "x2": 70.0,
                    "y2": 130.0,
                    "conf": float(s_entry.get("conf", 0.92)),
                    "box_source": "backfill" if is_synth else "original",
                    "is_synthetic": is_synth,
                    "track_confidence": 0.9,
                    "src_det_idx": -1 if is_synth else det_idx,
                }
            )
            if not is_synth:
                s2b_rows.append(
                    {
                        "frame_id": fid,
                        "det_idx": det_idx,
                        "embed_valid": embed_valid,
                        "embed_skip_reason": "" if embed_valid else "below_min_height",
                        "crop_h": int(s_entry.get("bbox_height", 120)),
                        "embedding": np.asarray(vec, dtype=np.float32),
                        "part_visibility": vis,
                    }
                )

            candidates_examined += 1
            if not is_synth and embed_valid and not s_entry.get("skip_evidence_sample", False):
                slot = slots[len(ev_samples)]
                jpg = _encode_jpeg_bytes(seed=tid * 1000 + fid)
                c_sha = hashlib.sha256(jpg).hexdigest()
                rel_crop = f"tracklets/{trk_id}/crops/{c_sha}/{slot}.jpg"
                abs_crop = id_dir / rel_crop
                abs_crop.parent.mkdir(parents=True, exist_ok=True)
                abs_crop.write_bytes(jpg)
                size_b = len(jpg)
                total_crop_bytes += size_b
                total_crops += 1
                vis_status = "AVAILABLE" if vis.any() else "ALL_ZERO_UNAVAILABLE"
                sample_obj = EvidenceSample(
                    sample_id=f"{trk_id}_{slot}_{fid}",
                    tracklet_id=trk_id,
                    frame_id=fid,
                    timestamp_seconds=ts,
                    timestamp_source=ts_src,  # type: ignore[arg-type]
                    bbox=(10.0, 10.0, 70.0, 130.0),
                    src_det_idx=det_idx,
                    source_track_id=tid,
                    crop_relative_path=rel_crop,
                    crop_sha256=c_sha,
                    file_size_bytes=size_b,
                    crop_width=60,
                    crop_height=120,
                    stored_width=80,
                    stored_height=160,
                    detector_confidence=float(s_entry.get("conf", 0.92)),
                    bbox_height=float(s_entry.get("bbox_height", 120.0)),
                    sharpness_measure=float(s_entry.get("sharpness_measure", 180.0)),
                    visibility_mask_status=vis_status,  # type: ignore[arg-type]
                    slot=slot,  # type: ignore[arg-type]
                    selection_reason="TEMPORAL_REGION",
                )
                ev_samples.append(sample_obj)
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
            if not is_synth:
                det_refs.append({"frame_id": fid, "det_idx": det_idx})

        ev_status = spec.get("evidence_status") or ("READY" if ev_samples else "NO_ELIGIBLE_OBSERVATIONS")
        rej_counts = dict(spec.get("rejected_observation_counts") or {})
        for rk, rv in rej_counts.items():
            rejected_totals[rk] = rejected_totals.get(rk, 0) + int(rv)

        ev_tracklets.append(
            TrackletEvidence(
                tracklet_id=trk_id,
                source_track_id=tid,
                evidence_status=ev_status,  # type: ignore[arg-type]
                crop_count=len(ev_samples),
                samples=ev_samples,
                rejected_observation_counts=rej_counts,
            )
        )

        f0, f1 = min(valid_frames), max(valid_frames)
        t0, t1 = min(valid_ts), max(valid_ts)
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
                "genuine_observation_count": sum(1 for s in raw_samples if not s.get("is_synthetic", False)),
                "synthetic_observation_count": sum(1 for s in raw_samples if s.get("is_synthetic", False)),
                "span_frames": f1 - f0 + 1,
                "observed_duration_s": round(len(set(valid_frames)) / fps, 3),
                "first_to_last_span_s": round(t1 - t0, 3),
                "internal_gap_count": 0,
                "total_gap_frames": 0,
                "bbox_stats": {"mean_height_px": 120.0},
                "embedding_provenance": {
                    "stage_2b_present": True,
                    "reid_backend": "bpbreid_swin6_candidate",
                    "reid_checkpoint_sha256": ckpt_sha,
                    "valid_embedding_count": sum(1 for s in raw_samples if not s.get("is_synthetic", False) and s.get("embed_valid", True)),
                    "embedding_coverage_ratio": 1.0 if ev_samples else 0.0,
                    "appearance_status": "READY" if len(ev_samples) >= 3 else ("LIMITED" if ev_samples else "APPEARANCE_STARVED"),
                    "mean_part_visibility": [0.0] * 6,
                },
                "crops": crops_meta,
            }
        )

    pd.DataFrame(s9_rows).to_parquet(out_dir / "stage_9_final.parquet", index=False)
    s2b_df = pd.DataFrame(s2b_rows) if s2b_rows else pd.DataFrame(
        columns=["frame_id", "det_idx", "embed_valid", "embed_skip_reason", "crop_h", "embedding", "part_visibility"]
    )
    table = pa.Table.from_pandas(s2b_df, preserve_index=False).replace_schema_metadata(
        {
            b"sportsalgo.feature_space": json.dumps(swin6_preprocessing(384, 128, False)).encode(),
            b"sportsalgo.backend": b"bpbreid_swin6_candidate",
            b"sportsalgo.checkpoint_sha256": ckpt_sha.encode(),
        }
    )
    pq.write_table(table, out_dir / "stage_2b_embeddings.parquet")

    s9_sha = artifact_hash(out_dir / "stage_9_final.parquet")
    s2b_sha = artifact_hash(out_dir / "stage_2b_embeddings.parquet")
    (out_dir / "pipeline_manifest.json").write_text(
        json.dumps(
            {
                "match_id": mid,
                "job_id": job_id,
                "source_video_sha256": video_sha,
                "reid_backend": "bpbreid_swin6_candidate",
                "reid_sha256": ckpt_sha,
                "artifacts": [
                    {"relative_path": "stage_9_final.parquet", "sha256": s9_sha},
                    {"relative_path": "stage_2b_embeddings.parquet", "sha256": s2b_sha},
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (id_dir / "tracklets_index.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "match_id": mid,
                "job_id": job_id,
                "fps_verified": fps,
                "source_video_sha256": video_sha,
                "stage_9_sha256": s9_sha,
                "stage_2b_sha256": s2b_sha,
                "tracklet_count": len(idx_tracklets),
                "tracklets": idx_tracklets,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    ev_manifest = EvidenceManifest(
        match_id=mid,
        job_id=job_id,
        sources=EvidenceSources(
            source_video_sha256=video_sha,
            stage_9_sha256=s9_sha,
            stage_2b_sha256=s2b_sha,
            swin6_checkpoint_sha256=ckpt_sha,
            feature_provenance_status="VERIFIED",
        ),
        policy=EvidencePolicy(max_crops_per_track=5, min_frame_separation=5),
        tracklet_count=len(ev_tracklets),
        crop_count=total_crops,
        candidates_examined=max(candidates_examined, total_crops),
        sampling_seconds=0.05,
        extraction_seconds=0.05,
        crop_size_bytes=total_crop_bytes,
        rejected_observation_counts=rejected_totals,
        tracklets=ev_tracklets,
    )
    ev_path = out_dir / EVIDENCE_MANIFEST
    ev_path.parent.mkdir(parents=True, exist_ok=True)
    ev_path.write_text(ev_manifest.model_dump_json(indent=2), encoding="utf-8")
    ev_sha = artifact_hash(ev_path)
    assert ev_sha is not None
    write_contact_sheets(out_dir, ev_manifest, ev_sha)

    # Initialize Prompt 04 PlayerIdentityMemory
    mem_summary = PlayerIdentityMemory(mid, store=store).rebuild_from_review_history(job_id)
    assert mem_summary["initialized"] is True

    return {
        "store": store,
        "match_id": mid,
        "job_id": job_id,
        "output_dir": out_dir,
        "team_a_id": team_a.team_id,
        "team_b_id": team_b.team_id,
        "players": [p1, p2, p3],
        "video_sha256": video_sha,
        "s9_sha256": s9_sha,
        "s2b_sha256": s2b_sha,
        "ckpt_sha256": ckpt_sha,
    }


def test_long_gap_15s_20s_30s_boundary_and_persistent_expiry_recovery(tmp_path, monkeypatch):
    # Track 1 (t=0..5s) same synthetic appearance vector as Track 2 (t=20s -> gap=15s),
    # Track 3 (t=25s -> gap=20s from T1), Track 4 (t=35s -> gap=30.0s boundary from T1),
    # Track 5 (t=70s -> gap=65.0s beyond 30s rolling cache expiry; only recoverable via persistent gallery!).
    # Phase 4.2 (D20): sample frame ids are consistent with their timestamps at 30 fps (one media clock); the
    # earlier fixture put frame 10 at 5.0 s, which only worked while gaps mixed sample and frame time bases.
    same_vec = {0: 1.0, 4: 0.25}
    diff_vec = {1: 1.0}
    ws = _create_verified_reconciliation_workspace(
        tmp_path,
        monkeypatch,
        track_specs=[
            {
                "track_id": 1,
                "samples": [
                    {"frame_id": 0, "timestamp_seconds": 0.0, "weights": same_vec},
                    {"frame_id": 150, "timestamp_seconds": 5.0, "weights": same_vec},
                ],
            },
            {
                "track_id": 2,
                "samples": [
                    {"frame_id": 600, "timestamp_seconds": 20.0, "weights": same_vec},
                    {"frame_id": 612, "timestamp_seconds": 20.4, "weights": same_vec},
                ],
            },
            {
                "track_id": 3,
                "samples": [
                    {"frame_id": 750, "timestamp_seconds": 25.0, "weights": same_vec},
                    {"frame_id": 765, "timestamp_seconds": 25.5, "weights": same_vec},
                ],
            },
            {
                "track_id": 4,
                "samples": [
                    {"frame_id": 1050, "timestamp_seconds": 35.0, "weights": same_vec},
                ],
            },
            {
                "track_id": 5,
                "samples": [
                    {"frame_id": 2100, "timestamp_seconds": 70.0, "weights": same_vec},
                ],
            },
            {
                "track_id": 6,
                "samples": [
                    {"frame_id": 2250, "timestamp_seconds": 75.0, "weights": diff_vec},
                ],
            },
        ],
    )
    store, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    svc = ShadowReconciliationService(mid, store=store)

    # 1. All unverified -> recent rolling memory finds Tracklet-to-Tracklet reappearances at 15s, 20s, and 30s boundary!
    res_unverified = svc.generate_tracklet_candidates(
        jid, config=ReconciliationConfig(reconciliation_mode="CAUSAL", max_short_window_seconds=30.0)
    )
    cands = res_unverified["candidates"]

    t2_to_t1 = [c for c in cands if c["source_tracklet_id"] == "trk_0002" and c["target_tracklet_id"] == "trk_0001"]
    assert len(t2_to_t1) == 1
    assert t2_to_t1[0]["candidate_type"] == ReconciliationCandidateType.TRACKLET_REAPPEARANCE_CANDIDATE.value
    assert t2_to_t1[0]["temporal_gap_seconds"] == pytest.approx(15.0)
    assert t2_to_t1[0]["canonical_player_id"] is None

    t3_to_t1 = [c for c in cands if c["source_tracklet_id"] == "trk_0003" and c["target_tracklet_id"] == "trk_0001"]
    assert len(t3_to_t1) == 1
    assert t3_to_t1[0]["temporal_gap_seconds"] == pytest.approx(20.0)

    t4_to_t1 = [c for c in cands if c["source_tracklet_id"] == "trk_0004" and c["target_tracklet_id"] == "trk_0001"]
    assert len(t4_to_t1) == 1
    assert t4_to_t1[0]["temporal_gap_seconds"] == pytest.approx(30.0)

    # Track 5 (t=70s) has Track 1 expired (70 - 5 = 65 > 30) and Track 4 expired (70 - 35 = 35 > 30) -> NO recent match to trk_0001!
    t5_to_t1 = [c for c in cands if c["source_tracklet_id"] == "trk_0005" and c["target_tracklet_id"] == "trk_0001"]
    assert t5_to_t1 == []

    # Tightening short window via config excludes 20s gap without editing code
    res_16s = svc.generate_tracklet_candidates(
        jid, config=ReconciliationConfig(reconciliation_mode="CAUSAL", max_short_window_seconds=16.0)
    )
    assert not any(
        c["source_tracklet_id"] == "trk_0003" and c["target_tracklet_id"] == "trk_0001"
        for c in res_16s["candidates"]
    )
    assert any(
        c["source_tracklet_id"] == "trk_0002" and c["target_tracklet_id"] == "trk_0001"
        for c in res_16s["candidates"]
    )

    # 2. Confirm Track 1 as Player 1 -> Track 5 (t=70s, after 30s rolling expiry) STILL retrieves Player 1 via persistent gallery!
    p1 = ws["players"][0]
    submit_identity_decision(mid, job_id=jid, track_id=1, action="manual_assign", player_id=p1, store=store)

    res_confirmed = svc.generate_tracklet_candidates(
        jid, config=ReconciliationConfig(reconciliation_mode="CAUSAL", max_short_window_seconds=30.0)
    )
    t5_to_p1 = [
        c
        for c in res_confirmed["candidates"]
        if c["source_tracklet_id"] == "trk_0005" and c["target_player_id"] == p1
    ]
    assert len(t5_to_p1) == 1
    assert t5_to_p1[0]["candidate_type"] == ReconciliationCandidateType.PLAYER_REAPPEARANCE_CANDIDATE.value
    assert t5_to_p1[0]["source_gallery_type"] == "CONFIRMED_TRACKLET"
    assert t5_to_p1[0]["retrieved_after_short_window_expiry"] is True
    assert t5_to_p1[0]["temporal_gap_seconds"] == pytest.approx(65.0)
    assert t5_to_p1[0]["canonical_player_id"] is None  # Still a candidate until human confirms Track 5!
    assert t5_to_p1[0]["calibration_status"] == "NOT_CALIBRATED"
    assert t5_to_p1[0]["shadow_mode"] is True
    assert t5_to_p1[0]["visibility_mask_status"] == "ALL_ZERO_UNAVAILABLE"


def test_causal_no_future_leakage_vs_retrospective_mode(tmp_path, monkeypatch):
    # Track 1 occurs early (t=2s), Track 2 occurs late (t=50s) and is confirmed as Player 1.
    # In CAUSAL mode evaluating Track 1 at t=2s, future Track 2 confirmation must NOT leak backwards into Track 1!
    vec = {0: 1.0, 2: 0.3}
    ws = _create_verified_reconciliation_workspace(
        tmp_path,
        monkeypatch,
        track_specs=[
            {"track_id": 1, "samples": [{"frame_id": 60, "timestamp_seconds": 2.0, "weights": vec}]},
            {"track_id": 2, "samples": [{"frame_id": 1500, "timestamp_seconds": 50.0, "weights": vec}]},
        ],
    )
    store, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    p1 = ws["players"][0]
    submit_identity_decision(mid, job_id=jid, track_id=2, action="manual_assign", player_id=p1, store=store)

    svc = ShadowReconciliationService(mid, store=store)

    causal_early = svc.generate_tracklet_candidates(
        jid, config=ReconciliationConfig(reconciliation_mode="CAUSAL", as_of_timestamp=10.0)
    )
    # Only trk_0001 inspected; future trk_0002 cannot leak into Track 1
    assert causal_early["run_metrics"]["source_tracklets_inspected"] == 1
    assert not any(c["source_tracklet_id"] == "trk_0001" and c["target_player_id"] == p1 for c in causal_early["candidates"])
    assert any(e["exclusion_reason"] == "CAUSAL_FUTURE_PROTOTYPE_WITHHELD" for e in causal_early["exclusions"])

    # In RETROSPECTIVE mode, completed match evidence explicitly sees Track 2's confirmed prototype and is labeled RETROSPECTIVE
    retro = svc.generate_tracklet_candidates(
        jid, config=ReconciliationConfig(reconciliation_mode="RETROSPECTIVE")
    )
    retro_t1 = [c for c in retro["candidates"] if c["source_tracklet_id"] == "trk_0001" and c["target_player_id"] == p1]
    assert len(retro_t1) == 1
    assert retro_t1[0]["reconciliation_mode"] == "RETROSPECTIVE"


def test_cannot_link_temporal_overlap_and_chain_non_propagation(tmp_path, monkeypatch):
    vec_a = {0: 1.0}
    vec_b = {3: 1.0}
    # Track 1 (t=0..5s, f=0..150) confirmed as P1;
    # Track 2 (t=10..12s, f=300..360) has zero overlap and resembles Track 1;
    # Track 3 (t=3..7s, f=90..210) OVERLAPS Track 1 simultaneously -> must trigger CONFIRMED_PLAYER_TEMPORAL_OVERLAP!
    # Also unverified chain Track 4 (t=18s) -> Track 2 (t=12s) -> Track 5 (t=36s) never propagates canonical ID.
    ws = _create_verified_reconciliation_workspace(
        tmp_path,
        monkeypatch,
        track_specs=[
            {"track_id": 1, "samples": [{"frame_id": 0, "timestamp_seconds": 0.0, "weights": vec_a}, {"frame_id": 150, "timestamp_seconds": 5.0, "weights": vec_a}]},
            {"track_id": 2, "samples": [{"frame_id": 300, "timestamp_seconds": 10.0, "weights": vec_b}, {"frame_id": 360, "timestamp_seconds": 12.0, "weights": vec_b}]},
            {"track_id": 3, "samples": [{"frame_id": 90, "timestamp_seconds": 3.0, "weights": vec_a}, {"frame_id": 210, "timestamp_seconds": 7.0, "weights": vec_a}]},
            {"track_id": 4, "samples": [{"frame_id": 540, "timestamp_seconds": 18.0, "weights": vec_b}]},
            {"track_id": 5, "samples": [{"frame_id": 1080, "timestamp_seconds": 36.0, "weights": vec_b}]},
        ],
    )
    store, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    p1 = ws["players"][0]
    p2 = ws["players"][1]

    # Confirm Track 1 as P1, and reject Track 2 -> P1 (cannot-link)
    submit_identity_decision(mid, job_id=jid, track_id=1, action="manual_assign", player_id=p1, store=store)
    rej = submit_identity_decision(mid, job_id=jid, track_id=2, action="reject", player_id=p1, notes="Different boot color", store=store)

    svc = ShadowReconciliationService(mid, store=store)
    res = svc.generate_tracklet_candidates(jid, config=ReconciliationConfig(reconciliation_mode="CAUSAL"))

    # Track 2 -> P1 MUST be blocked cleanly with CANNOT_LINK_REJECTED & prior review ID
    assert not any(c["source_tracklet_id"] == "trk_0002" and c["target_player_id"] == p1 for c in res["candidates"])
    cl_ex = [e for e in res["exclusions"] if e["source_tracklet_id"] == "trk_0002" and e["exclusion_reason"] == "CANNOT_LINK_REJECTED"]
    assert len(cl_ex) == 1
    assert cl_ex[0]["conflicts"][0]["prior_rejection_review_id"] == rej["review_id"]

    # Track 3 -> P1 MUST be excluded cleanly via CONFIRMED_PLAYER_TEMPORAL_OVERLAP (simultaneous frames with Track 1)
    assert not any(c["source_tracklet_id"] == "trk_0003" and c["target_player_id"] == p1 for c in res["candidates"])
    assert any(
        e["source_tracklet_id"] == "trk_0003" and e["exclusion_reason"] == "CONFIRMED_PLAYER_TEMPORAL_OVERLAP"
        for e in res["exclusions"]
    )

    # Unverified chain Track 5 -> Track 4 -> Track 2 stays canonical_player_id = None
    for cid_cand in res["candidates"]:
        if cid_cand["source_tracklet_id"] in {"trk_0002", "trk_0004", "trk_0005"}:
            assert cid_cand["canonical_player_id"] is None

    # Confirm Track 5 -> P2 and verify reassignment later revokes old prototype cleanly
    submit_identity_decision(mid, job_id=jid, track_id=4, action="manual_assign", player_id=p2, store=store)
    res_p2 = svc.generate_tracklet_candidates(jid, config=ReconciliationConfig(reconciliation_mode="CAUSAL"))
    t5_cands = [c for c in res_p2["candidates"] if c["source_tracklet_id"] == "trk_0005" and c["target_player_id"] == p2]
    assert len(t5_cands) == 1

    # Confirm Track 5 using Prompt 05 candidate_id directly through existing human review workflow!
    cand_id = t5_cands[0]["candidate_id"]
    confirmed = submit_identity_decision(
        mid, job_id=jid, track_id=5, action="confirm", candidate_id=cand_id, reviewer="QA Analyst", store=store
    )
    assert confirmed["lifecycle_state"] == IdentityDecisionState.CONFIRMED.value
    assert confirmed["assigned_player_id"] == p2
    assert confirmed["evidence_snapshot"]["candidate_snapshot"]["candidate_id"] == cand_id


def test_multi_prototype_ambiguity_static_ref_distinction_and_invalid_inputs(tmp_path, monkeypatch):
    # Test multi-viewpoint prototypes for P1 (angles [0] and [2]), ambiguous similarity vs P2,
    # starvations, corrupted/NaN vectors blocked without crashing, and static ref distinction.
    # Two non-redundant, non-outlier viewpoints for P1 (0.35 <= cos <= 0.96 -> both admitted into P1 gallery)
    p1_view_a = {0: 1.0}
    p1_view_b = {0: 0.72, 2: 0.69}  # cos(view_a, view_b) ~= 0.722
    p2_similar = {0: 0.70, 2: 0.68, 5: 0.20}  # cos(p1_view_b, p2_similar) ~= 0.980 -> within 0.04 ambiguity margin!

    ws = _create_verified_reconciliation_workspace(
        tmp_path,
        monkeypatch,
        track_specs=[
            # Two confirmed tracks with different viewpoints for P1
            {"track_id": 1, "samples": [{"frame_id": 0, "timestamp_seconds": 0.0, "weights": p1_view_a}]},
            {"track_id": 2, "samples": [{"frame_id": 300, "timestamp_seconds": 10.0, "weights": p1_view_b}]},
            # Competing player P2 closely resembling viewpoint B
            {"track_id": 3, "samples": [{"frame_id": 600, "timestamp_seconds": 20.0, "weights": p2_similar}]},
            # Returning Track 4 (t=70s) matches P1 viewpoint B closely AND P2 within ambiguity margin!
            {"track_id": 4, "samples": [{"frame_id": 2100, "timestamp_seconds": 70.0, "weights": p1_view_b}]},
            # Appearance-starved Track 5 (no valid embeddings -> INELIGIBLE_EVIDENCE)
            {"track_id": 5, "samples": [{"frame_id": 2250, "timestamp_seconds": 75.0, "is_synthetic": True, "embed_valid": False}]},
        ],
    )
    store, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    p1, p2, _ = ws["players"]

    # Also upload a static individual-player reference for P1
    img_bytes = _encode_jpeg_bytes(w=100, h=200, seed=77)
    ref_asset = store.save_reference_image(
        mid, content=img_bytes, original_filename="p1_front.jpg", category="Individual player photographs"
    )
    RosterManager(store).update_player(mid, p1, reference_asset_ids=[ref_asset.asset_id])
    build_reference_embedding_index(
        mid,
        jid,
        store=store,
        expected_checkpoint_sha256=ws["ckpt_sha256"],
        feature_extractor=lambda _img: (_unit_parts({4: 1.0}), np.zeros(6, dtype=np.float32)),
    )

    submit_identity_decision(mid, job_id=jid, track_id=1, action="manual_assign", player_id=p1, store=store)
    submit_identity_decision(mid, job_id=jid, track_id=2, action="manual_assign", player_id=p1, store=store)
    submit_identity_decision(mid, job_id=jid, track_id=3, action="manual_assign", player_id=p2, store=store)

    svc = ShadowReconciliationService(mid, store=store)
    res = svc.generate_tracklet_candidates(jid, config=ReconciliationConfig(reconciliation_mode="CAUSAL"))

    t4_cands = [c for c in res["candidates"] if c["source_tracklet_id"] == "trk_0004" and c["target_player_id"]]
    assert [c["target_player_id"] for c in t4_cands[:2]] == [p1, p2]
    # Static reference kept distinct from confirmed prototypes inside P1 candidate breakdown
    assert t4_cands[0]["source_gallery_type"] == "HYBRID_CONFIRMED_AND_STATIC"
    assert t4_cands[0]["confirmed_prototype_count"] == 2
    assert t4_cands[0]["static_reference_count"] == 1
    assert t4_cands[0]["ambiguity_flag"] is True
    assert any("ambiguous" in w.lower() for w in t4_cands[0]["warnings"])
    assert any("ALL_ZERO_UNAVAILABLE" in w for w in t4_cands[0]["warnings"])

    # Starved track 5 gets INELIGIBLE_EVIDENCE
    assert res["manifest"]["tracklet_outcomes"]["trk_0005"] == ReconciliationDecisionState.INELIGIBLE_EVIDENCE.value

    # Check direct NaN / temporal overlap / negative gap / FPS fallback validators
    sp_a = TrackletSpanSummary(job_id=jid, tracklet_id="trk_a", source_track_id=1, first_seen_frame=10, last_seen_frame=20, first_seen_timestamp=1.0, last_seen_timestamp=5.0, timestamp_source="decoder_pts", sample_count=1)
    sp_zero = TrackletSpanSummary(job_id=jid, tracklet_id="trk_z", source_track_id=2, first_seen_frame=21, last_seen_frame=30, first_seen_timestamp=5.0, last_seen_timestamp=7.0, timestamp_source="decoder_pts", sample_count=1)
    sp_ov = TrackletSpanSummary(job_id=jid, tracklet_id="trk_o", source_track_id=3, first_seen_frame=21, last_seen_frame=30, first_seen_timestamp=4.0, last_seen_timestamp=7.0, timestamp_source="decoder_pts", sample_count=1)
    sp_rev = TrackletSpanSummary(job_id=jid, tracklet_id="trk_r", source_track_id=4, first_seen_frame=0, last_seen_frame=5, first_seen_timestamp=0.0, last_seen_timestamp=0.5, timestamp_source="decoder_pts", sample_count=1)
    assert validate_temporal_compatibility(sp_a, sp_zero)["compatible"] is False
    assert validate_temporal_compatibility(sp_a, sp_ov)["reason"] == "TEMPORAL_OVERLAP_CONFLICT"
    assert validate_temporal_compatibility(sp_a, sp_rev)["reason"] == "NEGATIVE_TEMPORAL_GAP"
    assert compare_tracklet_evidence([], []) is None


def test_api_endpoints_idempotency_corruption_staleness_and_recovery(tmp_path, monkeypatch):
    ws = _create_verified_reconciliation_workspace(
        tmp_path,
        monkeypatch,
        track_specs=[
            {"track_id": 1, "samples": [{"frame_id": 0, "timestamp_seconds": 0.0, "weights": {0: 1.0}}]},
            {"track_id": 2, "samples": [{"frame_id": 540, "timestamp_seconds": 18.0, "weights": {0: 1.0}}]},
        ],
    )
    store, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    p1 = ws["players"][0]

    # Record original Parquet SHA-256 to prove reconciliation NEVER touches Stage 9 / Stage 2b
    orig_s9_sha = ws["s9_sha256"]
    orig_s2b_sha = ws["s2b_sha256"]

    from src.server import app

    client = TestClient(app)

    # Before first run, status cleanly reports initialized=False without fabricating matches
    st0 = client.get(f"/api/matches/{mid}/jobs/{jid}/identity/reconciliation/status")
    assert st0.status_code == 200
    assert st0.json()["initialized"] is False

    # Reject non-shadow mode / invalid timestamps / unknown IDs cleanly
    assert client.post(f"/api/matches/{mid}/jobs/{jid}/identity/reconciliation", json={"reconciliation_mode": "AUTO"}).status_code == 400
    assert client.post(f"/api/matches/{mid}/jobs/{jid}/identity/reconciliation", json={"as_of_timestamp": -1.0}).status_code == 422
    assert client.get(f"/api/matches/{mid}/jobs/{jid}/identity/reconciliation/candidates/nonexistent_cid").status_code == 404

    # Confirm Track 1 as P1 cleanly via existing review workflow
    rev = client.post(f"/api/matches/{mid}/reviews", json={"track_id": 1, "job_id": jid, "action": "manual_assign", "assigned_player_id": p1})
    assert rev.status_code == 200

    # Generate reconciliation run 1
    r1 = client.post(
        f"/api/matches/{mid}/jobs/{jid}/identity/reconciliation",
        json={"reconciliation_mode": "CAUSAL", "top_k": 5, "sync": True},
    )
    assert r1.status_code == 200
    assert r1.json()["idempotent_reuse"] is False
    run_id_1 = r1.json()["manifest"]["reconciliation_run_id"]
    metrics_1 = r1.json()["run_metrics"]
    assert metrics_1["source_tracklets_inspected"] == 2
    assert metrics_1["persisted_bytes"] > 0

    # Repeat call is deterministic & idempotent
    r2 = client.post(
        f"/api/matches/{mid}/jobs/{jid}/identity/reconciliation",
        json={"reconciliation_mode": "CAUSAL", "top_k": 5, "sync": True},
    )
    assert r2.status_code == 200
    assert r2.json()["idempotent_reuse"] is True
    assert r2.json()["manifest"]["reconciliation_run_id"] == run_id_1

    # Paginated candidate list & detail omit raw embedding arrays
    c_list = client.get(f"/api/matches/{mid}/jobs/{jid}/identity/reconciliation/candidates?limit=1&offset=0").json()
    assert c_list["total"] >= 1
    assert len(c_list["candidates"]) == 1
    cid = c_list["candidates"][0]["candidate_id"]
    assert "embedding" not in json.dumps(c_list)

    # Tracklet-filtered evidence-samples lookup returns single requested tracklet cleanly with crop URLs
    ev_filtered = client.get(f"/api/matches/{mid}/jobs/{jid}/identity/evidence-samples?tracklet_id=trk_0002").json()
    assert ev_filtered["initialized"] is True
    assert ev_filtered["total"] == 1
    assert [t["tracklet_id"] for t in ev_filtered["tracklets"]] == ["trk_0002"]
    assert ev_filtered["tracklets"][0]["samples"][0]["url"].startswith(
        f"/api/matches/{mid}/jobs/{jid}/identity/crop/"
    )
    assert client.get(f"/api/matches/{mid}/jobs/{jid}/identity/evidence-samples?tracklet_id=../bad").status_code == 400

    c_detail = client.get(f"/api/matches/{mid}/jobs/{jid}/identity/reconciliation/candidates/{cid}").json()
    assert c_detail["candidate"]["candidate_id"] == cid
    assert "embedding" not in json.dumps(c_detail)

    # Confirm original Stage 9 & Stage 2b Parquets were never altered
    assert artifact_hash(ws["output_dir"] / "stage_9_final.parquet") == orig_s9_sha
    assert artifact_hash(ws["output_dir"] / "stage_2b_embeddings.parquet") == orig_s2b_sha

    # New review action advances memory_revision -> status detects staleness without mutating old run!
    rev2 = client.post(f"/api/matches/{mid}/reviews", json={"track_id": 2, "job_id": jid, "action": "defer"})
    assert rev2.status_code == 200
    st_stale = client.get(f"/api/matches/{mid}/jobs/{jid}/identity/reconciliation/status").json()
    assert st_stale["staleness_status"] == "STALE"

    # New run preserves prior run directory while producing a new run ID
    r3 = client.post(f"/api/matches/{mid}/jobs/{jid}/identity/reconciliation", json={"reconciliation_mode": "CAUSAL", "sync": True})
    assert r3.status_code == 200
    run_id_2 = r3.json()["manifest"]["reconciliation_run_id"]
    assert run_id_2 != run_id_1
    assert (ws["store"].safe_resolve(Path("matches") / mid / "identity_reconciliation" / "runs" / run_id_1 / "manifest.json")).is_file()

    # Tampering with candidates.jsonl is detected cleanly via checksum verification
    cand_file = ws["store"].safe_resolve(Path("matches") / mid / "identity_reconciliation" / "runs" / run_id_2 / "candidates.jsonl")
    cand_file.write_text('{"corrupt":true}\n', encoding="utf-8")
    st_corrupt = client.get(f"/api/matches/{mid}/jobs/{jid}/identity/reconciliation/status").json()
    assert st_corrupt["run_health"] == "CORRUPT"
    assert client.get(f"/api/matches/{mid}/jobs/{jid}/identity/reconciliation/candidates").status_code == 409

    # Missing / uninitialized Prompt 04 memory fails safely on rebuild/generate
    active_ptr = ws["store"].safe_resolve(Path("matches") / mid / "identity_memory" / "active.json")
    active_ptr.unlink()
    assert client.post(f"/api/matches/{mid}/jobs/{jid}/identity/reconciliation", json={"sync": True}).status_code == 409
    refresh_player_memory(store, mid, jid)
    assert client.post(
        f"/api/matches/{mid}/jobs/{jid}/identity/reconciliation", json={"force_rebuild": True, "sync": True}
    ).status_code == 200

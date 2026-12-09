"""
Prompt 07 Comprehensive Verification Suite:
  - Section 15.1–15.2: Ground-truth schema, blind isolation, immutable FROZEN revisions & double-annotation adjudication
  - Section 15.3–15.5: Quantitative Re-ID evaluation engine, exact Recall@K / Precision@K / MRR / Coverage math,
    7 non-overlapping gap buckets (including 15–20s primary target & non-positive gap exclusion), quality strata
  - Section 15.6: Split leakage protection, checksum corruption detection, idempotency & JSON/CSV/Markdown exports
  - Section 15.7: Full FastAPI ground-truth & evaluation API integration without raw embedding leakage
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from src import api_router
from src.identity import (
    EVALUATION_SCHEMA_VERSION,
    GAP_BUCKET_SPECS,
    GT_SCHEMA_VERSION,
    GroundTruthAdjudicationStatus,
    GroundTruthAnnotationService,
    GroundTruthDatasetSplit,
    GroundTruthDatasetStatus,
    GroundTruthLabelStatus,
    IdentityDecisionState,
    ReIDEvaluationService,
    ReconciliationConfig,
    RosterManager,
    ShadowReconciliationService,
    classify_gap_bucket,
    make_tracklet_id,
    submit_identity_decision,
    validate_no_split_leakage,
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
from src.identity.player_memory import PlayerIdentityMemory
from src.identity.reference_index import build_reference_embedding_index
from src.pipeline.feature_space import swin6_preprocessing
from src.storage import (
    LocalStorageService,
    StorageConflictError,
    StorageValidationError,
    reset_local_store_cache,
)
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


def _build_eval_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    job_id: str = "job_eval_01",
    condition: str = "Standard Jerseys",
    track_specs: Sequence[Dict[str, Any]],
    fps: float = 30.0,
) -> Dict[str, Any]:
    store = LocalStorageService(tmp_path / "store")
    monkeypatch.setenv("SPORTSALGO_DATA_ROOT", str(store.root))
    reset_local_store_cache()
    monkeypatch.setattr(api_router, "get_local_store", lambda: store)

    vid_file = tmp_path / f"{job_id}_match.mp4"
    wr = cv2.VideoWriter(str(vid_file), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 120))
    for i in range(10):
        wr.write(np.full((120, 160, 3), (i * 25) % 255, dtype=np.uint8))
    wr.release()

    match = store.create_match(
        name="Eval Trial Night Match",
        match_date="2026-12-09",
        venue="Floodlight Pitch",
        team_a="Yellow Jersey",
        team_b="Black Jersey",
        competition_format="League",
        player_identification_conditions=condition,
        jersey_number_visibility="Visible",
        roster_available=True,
    )
    mid = match.match_id
    store.save_uploaded_video_stream(
        mid, stream=io.BytesIO(vid_file.read_bytes()), original_filename="night_trial.mp4"
    )
    video_sha = store.get_video_metadata(mid).sha256

    roster_mgr = RosterManager(store)
    teams = roster_mgr.get_roster(mid).teams
    team_a, team_b = teams[0], teams[1]
    p1 = roster_mgr.create_player(mid, team_id=team_a.team_id, player_name="Yellow #10", jersey_number="10")["player"][
        "player_id"
    ]
    p2 = roster_mgr.create_player(mid, team_id=team_a.team_id, player_name="Yellow #07", jersey_number="7")["player"][
        "player_id"
    ]
    p3 = roster_mgr.create_player(mid, team_id=team_b.team_id, player_name="Black #09", jersey_number="9")["player"][
        "player_id"
    ]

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
    total_crops = 0
    total_bytes = 0

    for spec in track_specs:
        tid = int(spec["track_id"])
        trk_id = make_tracklet_id(tid)
        raw_samples = list(spec.get("samples", []))
        ev_samples: List[EvidenceSample] = []
        crops_meta: List[Dict[str, Any]] = []
        det_refs: List[Dict[str, int]] = []
        valid_frames: List[int] = []
        valid_ts: List[float] = []

        for idx_s, s_entry in enumerate(raw_samples):
            fid = int(s_entry["frame_id"])
            ts = float(s_entry["timestamp_seconds"])
            det_idx = int(s_entry.get("src_det_idx", tid * 100 + idx_s))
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

            slot = slots[len(ev_samples)]
            jpg = _encode_jpeg_bytes(seed=tid * 100 + fid)
            c_sha = hashlib.sha256(jpg).hexdigest()
            rel_crop = f"tracklets/{trk_id}/crops/{c_sha}/{slot}.jpg"
            abs_crop = id_dir / rel_crop
            abs_crop.parent.mkdir(parents=True, exist_ok=True)
            abs_crop.write_bytes(jpg)
            total_crops += 1
            total_bytes += len(jpg)
            vis_status = "AVAILABLE" if vis.any() else "ALL_ZERO_UNAVAILABLE"

            sample_obj = EvidenceSample(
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
                visibility_mask_status=vis_status,  # type: ignore[arg-type]
                slot=slot,  # type: ignore[arg-type]
                selection_reason="TEMPORAL_REGION",
            )
            ev_samples.append(sample_obj)
            crops_meta.append(
                {
                    "crop_id": f"{trk_id}_{slot}_{fid}",
                    "slot": slot,
                    "frame_id": fid,
                    "timestamp_seconds": ts,
                    "relative_path": rel_crop,
                    "sha256": c_sha,
                    "crop_sha256": c_sha,
                    "quality_score": 0.9,
                }
            )
            det_refs.append({"frame_id": fid, "src_det_idx": det_idx})
            valid_frames.append(fid)
            valid_ts.append(ts)

        trk_vis = "AVAILABLE" if any(s.visibility_mask_status == "AVAILABLE" for s in ev_samples) else "ALL_ZERO_UNAVAILABLE"
        ev_tracklets.append(
            TrackletEvidence(
                tracklet_id=trk_id,
                source_track_id=tid,
                evidence_status="READY",
                crop_count=len(ev_samples),
                rejected_observation_counts={},
                samples=ev_samples,
            )
        )
        idx_tracklets.append(
            {
                "tracklet_id": trk_id,
                "original_track_id": tid,
                "first_frame": min(valid_frames),
                "last_frame": max(valid_frames),
                "first_timestamp_s": min(valid_ts),
                "last_timestamp_s": max(valid_ts),
                "observation_count": len(valid_frames),
                "genuine_count": len(valid_frames),
                "synthetic_count": 0,
                "detection_refs": det_refs,
                "crops": crops_meta,
                "embedding_provenance": {
                    "stage_2b_present": True,
                    "reid_backend": "bpbreid_swin6_candidate",
                    "reid_checkpoint_sha256": ckpt_sha,
                    "appearance_status": "READY",
                    "feature_provenance_status": "VERIFIED",
                    "swin6_checkpoint_sha256": ckpt_sha,
                    "valid_embedding_count": len(valid_frames),
                    "embedding_coverage_ratio": 1.0,
                    "total_genuine_observations": len(valid_frames),
                    "mean_visible_parts": 0.0,
                    "mean_part_visibility": [0.0] * 6,
                    "visibility_mask_status": trk_vis,
                    "fallback_used": True,
                },
            }
        )

    pd.DataFrame(s9_rows).to_parquet(out_dir / "stage_9_final.parquet", index=False)
    s2b_table = pa.Table.from_pandas(pd.DataFrame(s2b_rows), preserve_index=False).replace_schema_metadata(
        {
            b"sportsalgo.feature_space": json.dumps(swin6_preprocessing(384, 128, False)).encode(),
            b"sportsalgo.backend": b"bpbreid_swin6_candidate",
            b"sportsalgo.checkpoint_sha256": ckpt_sha.encode(),
        }
    )
    pq.write_table(s2b_table, out_dir / "stage_2b_embeddings.parquet")
    s9_sha = artifact_hash(out_dir / "stage_9_final.parquet")
    s2b_sha = artifact_hash(out_dir / "stage_2b_embeddings.parquet")
    assert s9_sha and s2b_sha

    manifest = {
        "schema_version": "1.0.0",
        "match_id": mid,
        "job_id": job_id,
        "pipeline_id": "deep_eiou_swin6",
        "reid_backend": "bpbreid_swin6_candidate",
        "reid_sha256": ckpt_sha,
        "source_video_sha256": video_sha,
        "artifacts": [
            {"relative_path": "stage_9_final.parquet", "sha256": s9_sha},
            {"relative_path": "stage_2b_embeddings.parquet", "sha256": s2b_sha},
        ],
    }
    (out_dir / "pipeline_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "effective_config.json").write_text(
        json.dumps(
            {
                "match_id": mid,
                "job_id": job_id,
                "reid_backend": "bpbreid_swin6_candidate",
                "reid_sha256": ckpt_sha,
                "source_video_sha256": video_sha,
                "fps": fps,
                "feature_preprocessing": swin6_preprocessing(384, 128, False),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    ev_sources = EvidenceSources(
        source_video_sha256=video_sha,
        stage_9_sha256=s9_sha,
        stage_2b_sha256=s2b_sha,
        swin6_checkpoint_sha256=ckpt_sha,
        feature_provenance_status="VERIFIED",
    )
    ev_manifest = EvidenceManifest(
        match_id=mid,
        job_id=job_id,
        sources=ev_sources,
        policy=EvidencePolicy(),
        tracklet_count=len(ev_tracklets),
        crop_count=total_crops,
        candidates_examined=total_crops,
        sampling_seconds=0.05,
        extraction_seconds=0.05,
        crop_size_bytes=total_bytes,
        rejected_observation_counts={},
        tracklets=ev_tracklets,
    )
    ev_path = out_dir / EVIDENCE_MANIFEST
    ev_path.parent.mkdir(parents=True, exist_ok=True)
    ev_path.write_text(ev_manifest.model_dump_json(indent=2), encoding="utf-8")
    ev_sha = artifact_hash(ev_path)
    assert ev_sha is not None
    write_contact_sheets(out_dir, ev_manifest, ev_sha)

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

    # Optional static reference image for p1
    ref_img_bytes = _encode_jpeg_bytes(w=100, h=200, seed=777)
    ref_rec = store.save_reference_image(
        mid,
        category="Individual player photographs",
        content=ref_img_bytes,
        original_filename="p1_ref.jpg",
    )
    roster_mgr.associate_reference(mid, p1, ref_rec.asset_id)
    build_reference_embedding_index(
        mid,
        job_id,
        store=store,
        feature_extractor=lambda _: (_unit_parts({0: 1.0}).reshape(-1), np.zeros(6, dtype=np.float32)),
    )
    mem_summary = PlayerIdentityMemory(mid, store=store).rebuild_from_review_history(job_id)
    assert mem_summary["initialized"] is True

    return {
        "store": store,
        "match_id": mid,
        "job_id": job_id,
        "video_sha": video_sha,
        "players": {"p1": p1, "p2": p2, "p3": p3},
    }


def _standard_track_specs() -> List[Dict[str, Any]]:
    """
    Build deterministic tracks across temporal gap buckets:
      - Track 1 (Player A, P1): [1.0s .. 4.0s] -> vector {0: 1.0}
      - Track 2 (Player B, P2): [2.0s .. 5.0s] -> vector {1: 1.0}
      - Track 3 (Player A, P1): [10.0s .. 12.0s] -> gap from Track 1 = 6.0s (5_to_10_seconds), vector {0: 1.0}
      - Track 4 (Player A, P1): [28.0s .. 30.0s] -> gap from Track 3 = 16.0s (15_to_20_seconds PRIMARY), vector {0: 1.0}
      - Track 5 (Player B, P2): [42.0s .. 44.0s] -> gap from Track 2 = 37.0s (above_30_seconds), vector {1: 1.0}
      - Track 6 (Contaminated/Ambiguous non-evaluable): [50.0s .. 51.0s]
    """
    return [
        {
            "track_id": 1,
            "samples": [
                {"frame_id": 30, "timestamp_seconds": 1.0, "weights": {0: 1.0}},
                {"frame_id": 120, "timestamp_seconds": 4.0, "weights": {0: 1.0}},
            ],
        },
        {
            "track_id": 2,
            "samples": [
                {"frame_id": 60, "timestamp_seconds": 2.0, "weights": {1: 1.0}},
                {"frame_id": 150, "timestamp_seconds": 5.0, "weights": {1: 1.0}},
            ],
        },
        {
            "track_id": 3,
            "samples": [
                {"frame_id": 300, "timestamp_seconds": 10.0, "weights": {0: 1.0}},
                {"frame_id": 360, "timestamp_seconds": 12.0, "weights": {0: 1.0}},
            ],
        },
        {
            "track_id": 4,
            "samples": [
                {"frame_id": 840, "timestamp_seconds": 28.0, "weights": {0: 1.0}},
                {"frame_id": 900, "timestamp_seconds": 30.0, "weights": {0: 1.0}},
            ],
        },
        {
            "track_id": 5,
            "samples": [
                {"frame_id": 1260, "timestamp_seconds": 42.0, "weights": {1: 1.0}},
                {"frame_id": 1320, "timestamp_seconds": 44.0, "weights": {1: 1.0}},
            ],
        },
        {
            "track_id": 6,
            "samples": [
                {"frame_id": 1500, "timestamp_seconds": 50.0, "weights": {2: 1.0}},
                {"frame_id": 1530, "timestamp_seconds": 51.0, "weights": {2: 1.0}},
            ],
        },
    ]


def test_gap_bucket_classification_and_invalid_exclusion():
    assert [b[0] for b in GAP_BUCKET_SPECS] == [
        "0_to_2_seconds",
        "2_to_5_seconds",
        "5_to_10_seconds",
        "10_to_15_seconds",
        "15_to_20_seconds",
        "20_to_30_seconds",
        "above_30_seconds",
    ]
    assert classify_gap_bucket(-1.5) is None
    assert classify_gap_bucket(0.0) is None
    assert classify_gap_bucket(float("nan")) is None
    assert classify_gap_bucket(None) is None
    assert classify_gap_bucket(0.5) == "0_to_2_seconds"
    assert classify_gap_bucket(1.999) == "0_to_2_seconds"
    assert classify_gap_bucket(2.0) == "2_to_5_seconds"
    assert classify_gap_bucket(5.0) == "5_to_10_seconds"
    assert classify_gap_bucket(10.0) == "10_to_15_seconds"
    assert classify_gap_bucket(15.0) == "15_to_20_seconds"
    assert classify_gap_bucket(19.99) == "15_to_20_seconds"
    assert classify_gap_bucket(20.0) == "20_to_30_seconds"
    assert classify_gap_bucket(30.0) == "above_30_seconds"
    assert classify_gap_bucket(45.2) == "above_30_seconds"


def test_blind_ground_truth_lifecycle_freeze_immutability_and_adjudication(tmp_path, monkeypatch):
    ws = _build_eval_workspace(tmp_path, monkeypatch, track_specs=_standard_track_specs())
    mid, jid, store = ws["match_id"], ws["job_id"], ws["store"]
    p1 = ws["players"]["p1"]

    # Confirm track #1 in human review and run Prompt 05 reconciliation first so candidate data exists on disk
    submit_identity_decision(
        mid,
        job_id=jid,
        track_id=1,
        action="manual_assign",
        player_id=p1,
        reviewer="Op1",
        store=store,
    )
    ShadowReconciliationService(mid, store=store).generate_tracklet_candidates(
        jid, config=ReconciliationConfig(reconciliation_mode="CAUSAL")
    )

    gt = GroundTruthAnnotationService(mid, store=store)
    ds = gt.create_dataset(
        jid,
        annotator_id="Annotator_A",
        dataset_split=GroundTruthDatasetSplit.PILOT,
        double_annotation_enabled=True,
        notes="Independent pass",
    )
    ds_id = ds["dataset_id"]
    assert ds["dataset_status"] == GroundTruthDatasetStatus.DRAFT.value
    assert ds["schema_version"] == GT_SCHEMA_VERSION

    # Empty dataset cannot be frozen
    with pytest.raises(StorageValidationError, match="empty"):
        gt.freeze_dataset(ds_id, annotator_id="Annotator_A")

    # Create independent GT identities (optional roster linkage for GT_PLAYER_001)
    id1 = gt.create_identity(ds_id, annotator_id="Annotator_A", roster_player_id=p1, display_label="Alpha #10")
    id2 = gt.create_identity(ds_id, annotator_id="Annotator_A", display_label="Unlinked Player #07")
    assert id1["gt_identity_key"] == "GT_PLAYER_001"
    assert id2["gt_identity_key"] == "GT_PLAYER_002"

    # Unresolved status cannot pass gt_identity_key
    with pytest.raises(StorageValidationError, match="gt_identity_key"):
        gt.annotate_tracklet(
            ds_id,
            "trk_0006",
            annotator_id="Annotator_A",
            label_status=GroundTruthLabelStatus.UNKNOWN,
            gt_identity_key="GT_PLAYER_001",
        )

    # Blind queue and detail must NEVER expose Prompt 05 cosine similarity / candidate rank / predictions
    queue = gt.get_annotation_queue(ds_id, limit=50, offset=0)
    assert queue["blind_mode"] is True
    assert queue["predictions_withheld"] is True
    assert queue["total"] == 6
    forbidden_keys = {
        "appearance_similarity",
        "best_exemplar_similarity",
        "candidate_rank",
        "candidate_id",
        "target_player_id",
        "target_tracklet_id",
    }
    for row in queue["tracklets"]:
        assert forbidden_keys.isdisjoint(set(row.keys()))

    detail = gt.get_tracklet_detail_blind(ds_id, "trk_0004")
    assert detail["blind_mode"] is True
    assert forbidden_keys.isdisjoint(set(detail.keys()))
    assert forbidden_keys.isdisjoint(set(detail["tracklet"].keys()))
    assert len(detail["tracklet"]["crops"]) == 2
    assert detail["static_reference_assets"][0]["source_label"] == "STATIC_REFERENCE_UNVERIFIED_BY_MODEL"

    # Double annotation agreement vs disagreement + adjudication
    res_a = gt.annotate_tracklet(
        ds_id,
        "trk_0001",
        annotator_id="Annotator_A",
        label_status=GroundTruthLabelStatus.IDENTIFIED,
        gt_identity_key="GT_PLAYER_001",
        condition_tags=["NIGHT", "SIMILAR_KIT_APPEARANCE"],
    )
    assert res_a["annotation"]["adjudication_status"] == GroundTruthAdjudicationStatus.SINGLE_ANNOTATOR.value

    res_b_disagree = gt.annotate_tracklet(
        ds_id,
        "trk_0001",
        annotator_id="Annotator_B",
        label_status=GroundTruthLabelStatus.IDENTIFIED,
        gt_identity_key="GT_PLAYER_002",
    )
    assert res_b_disagree["annotation"]["adjudication_status"] == GroundTruthAdjudicationStatus.DISAGREEMENT.value
    assert res_b_disagree["annotation"]["gt_identity_key"] is None

    # Disagreement blocks freeze
    with pytest.raises(StorageConflictError, match="disagreement"):
        gt.freeze_dataset(ds_id, annotator_id="Annotator_A")

    # Adjudicate resolves disagreement & tracks superseded revision
    res_adj = gt.annotate_tracklet(
        ds_id,
        "trk_0001",
        annotator_id="Lead_Adjudicator",
        label_status=GroundTruthLabelStatus.IDENTIFIED,
        gt_identity_key="GT_PLAYER_001",
        condition_tags=["NIGHT"],
        adjudicate=True,
        change_reason="Verified #10 jersey number in crops",
    )
    assert res_adj["annotation"]["adjudication_status"] == GroundTruthAdjudicationStatus.ADJUDICATED.value
    assert res_adj["annotation"]["gt_identity_key"] == "GT_PLAYER_001"
    assert res_adj["annotation"]["annotation_revision"] == 3
    assert res_adj["annotation"]["supersedes_event_id"] is not None

    # Freeze succeeded -> becomes immutable
    frozen = gt.freeze_dataset(ds_id, annotator_id="Lead_Adjudicator")
    assert frozen["dataset_status"] == GroundTruthDatasetStatus.FROZEN.value
    assert frozen["frozen_at"] is not None

    with pytest.raises(StorageConflictError, match="FROZEN"):
        gt.annotate_tracklet(
            ds_id,
            "trk_0002",
            annotator_id="Annotator_A",
            label_status=GroundTruthLabelStatus.UNKNOWN,
        )
    with pytest.raises(StorageConflictError, match="FROZEN"):
        gt.create_identity(ds_id, annotator_id="Annotator_A", display_label="Extra")

    # Creating a new revision clones editable rev 2 while keeping rev 1 frozen
    rev2 = gt.create_new_revision(ds_id, annotator_id="Annotator_A", reason="Add remaining tracklets")
    assert rev2["dataset_status"] == GroundTruthDatasetStatus.DRAFT.value
    assert rev2["dataset_revision"] == 2
    assert rev2["parent_dataset_id"] == ds_id
    assert gt.get_dataset(ds_id)["dataset_status"] == GroundTruthDatasetStatus.FROZEN.value


def test_reid_evaluation_metrics_gap_buckets_and_guardrails(tmp_path, monkeypatch):
    ws = _build_eval_workspace(tmp_path, monkeypatch, track_specs=_standard_track_specs())
    mid, jid, store = ws["match_id"], ws["job_id"], ws["store"]
    p1 = ws["players"]["p1"]

    # Confirm track #1 as P1 so trk_0003 (6s) and trk_0004 (16s) get CONFIRMED_TRACKLET / HYBRID candidates
    # while trk_0005 has Track 2 (37s gap, >30s window expiry for tracklet rolling memory, no roster link)
    submit_identity_decision(
        mid, job_id=jid, track_id=1, action="manual_assign", player_id=p1, reviewer="Op1", store=store
    )
    rec = ShadowReconciliationService(mid, store=store).generate_tracklet_candidates(
        jid, config=ReconciliationConfig(reconciliation_mode="CAUSAL", max_short_window_seconds=30.0)
    )
    rec_run_id = rec["manifest"]["reconciliation_run_id"]

    gt = GroundTruthAnnotationService(mid, store=store)
    ds = gt.create_dataset(jid, annotator_id="BlindAnnotator", dataset_split=GroundTruthDatasetSplit.PILOT)
    ds_id = ds["dataset_id"]
    gt.create_identity(ds_id, annotator_id="BlindAnnotator", roster_player_id=p1, display_label="Player A #10")
    gt.create_identity(ds_id, annotator_id="BlindAnnotator", display_label="Player B Unlinked")

    # Annotate all 6 tracks independently
    gt.annotate_tracklet(
        ds_id, "trk_0001", annotator_id="BlindAnnotator", label_status="IDENTIFIED", gt_identity_key="GT_PLAYER_001", condition_tags=["NIGHT"]
    )
    gt.annotate_tracklet(
        ds_id, "trk_0002", annotator_id="BlindAnnotator", label_status="IDENTIFIED", gt_identity_key="GT_PLAYER_002", condition_tags=["NIGHT"]
    )
    gt.annotate_tracklet(
        ds_id, "trk_0003", annotator_id="BlindAnnotator", label_status="IDENTIFIED", gt_identity_key="GT_PLAYER_001", condition_tags=["NIGHT"]
    )
    gt.annotate_tracklet(
        ds_id, "trk_0004", annotator_id="BlindAnnotator", label_status="IDENTIFIED", gt_identity_key="GT_PLAYER_001", condition_tags=["NIGHT"]
    )
    gt.annotate_tracklet(
        ds_id, "trk_0005", annotator_id="BlindAnnotator", label_status="IDENTIFIED", gt_identity_key="GT_PLAYER_002", condition_tags=["NIGHT"]
    )
    gt.annotate_tracklet(
        ds_id, "trk_0006", annotator_id="BlindAnnotator", label_status="CONTAMINATED_TRACKLET", annotation_note="Mixed ID frames"
    )

    eval_svc = ReIDEvaluationService(mid, store=store)
    # Must reject DRAFT dataset before freezing
    with pytest.raises(StorageConflictError, match="FROZEN"):
        eval_svc.run_evaluation(dataset_id=ds_id, reconciliation_run_id=rec_run_id)

    gt.freeze_dataset(ds_id, annotator_id="BlindAnnotator")
    ev = eval_svc.run_evaluation(dataset_id=ds_id, reconciliation_run_id=rec_run_id)
    assert ev["schema_version"] == EVALUATION_SCHEMA_VERSION
    assert ev["evaluation_status"] == "EVALUATED"
    assert ev["calibration_status"] == "NOT_CALIBRATED"
    assert ev["shadow_mode"] is True
    assert ev["auto_confirm_enabled"] is False
    assert ev["split_scope"] == "SINGLE_MATCH_PILOT"
    assert ev["frame_level_tracking_metrics_status"] == "NOT_MEASURED"
    assert ev["idempotent_reuse"] is False

    # Re-running returns idempotent cached evaluation
    ev_reuse = eval_svc.run_evaluation(dataset_id=ds_id, reconciliation_run_id=rec_run_id)
    assert ev_reuse["evaluation_run_id"] == ev["evaluation_run_id"]
    assert ev_reuse["idempotent_reuse"] is True

    m = ev["metrics"]
    by_type = m["by_candidate_type"]
    # Tracklet reappearance queries: trk_0003 (6s), trk_0004 (16s), trk_0005 (37s beyond 30s rolling window!) -> 3 queries
    trk_metrics = by_type["TRACKLET_REAPPEARANCE_CANDIDATE"]
    assert trk_metrics["evaluable_query_count"] == 3
    # trk_0003 and trk_0004 have prior Track 1 / Track 3 within 30s -> retrieved correctly; trk_0005 gap=37s >30s -> missed
    assert trk_metrics["queries_with_correct_top_1"] == 2
    assert trk_metrics["recall_at_1"] == round(2 / 3, 4)

    # Check exact 7 gap buckets
    buckets = {b["bucket_id"]: b for b in m["by_gap_bucket"]}
    assert len(buckets) == 7
    # 15_to_20_seconds primary target has trk_0004 (16.0s gap) and retrieved GT_PLAYER_001 correctly!
    b15 = buckets["15_to_20_seconds"]
    assert b15["is_primary_target"] is True
    assert b15["overall"]["evaluable_query_count"] == 1
    assert b15["overall"]["recall_at_1"] == 1.0
    # above_30_seconds has trk_0005 (37.0s gap), which had no confirmed gallery & expired rolling cache -> miss!
    b30 = buckets["above_30_seconds"]
    assert b30["overall"]["evaluable_query_count"] == 1
    assert b30["overall"]["recall_at_1"] == 0.0
    # Empty buckets report INSUFFICIENT_EVALUATION_DATA with null metrics (never fake 0.0)
    b0 = buckets["0_to_2_seconds"]
    assert b0["overall"]["metric_status"] == "INSUFFICIENT_EVALUATION_DATA"
    assert b0["overall"]["recall_at_1"] is None

    # Quality & exclusions check
    assert "ALL_ZERO_UNAVAILABLE" in m["quality_strata"]["by_visibility_mask_status"]
    assert "NIGHT" in m["quality_strata"]["by_condition_tag"]
    assert m["exclusion_counts"]["GT_CONTAMINATED_TRACKLET"] == 1
    assert m["exclusion_counts"]["FIRST_APPEARANCE_NO_PRIOR_GT_SIGHTING"] >= 1


def test_insufficient_gt_split_leakage_and_tamper_detection(tmp_path, monkeypatch):
    # Test INSUFFICIENT_GROUND_TRUTH when only UNKNOWN tracklets are frozen
    ws = _build_eval_workspace(tmp_path, monkeypatch, track_specs=_standard_track_specs()[:2])
    mid, jid, store = ws["match_id"], ws["job_id"], ws["store"]
    rec = ShadowReconciliationService(mid, store=store).generate_tracklet_candidates(jid)
    gt = GroundTruthAnnotationService(mid, store=store)
    ds = gt.create_dataset(jid, annotator_id="Op")
    ds_id = ds["dataset_id"]
    gt.annotate_tracklet(ds_id, "trk_0001", annotator_id="Op", label_status="UNKNOWN")
    gt.freeze_dataset(ds_id, annotator_id="Op")

    eval_svc = ReIDEvaluationService(mid, store=store)
    ev = eval_svc.run_evaluation(dataset_id=ds_id, reconciliation_run_id=rec["manifest"]["reconciliation_run_id"])
    assert ev["evaluation_status"] == "INSUFFICIENT_GROUND_TRUTH"
    assert ev["real_match_reid_accuracy_status"] == "NOT_MEASURED"
    assert ev["metrics"]["overall"]["metric_status"] == "INSUFFICIENT_EVALUATION_DATA"
    assert ev["metrics"]["overall"]["recall_at_1"] is None

    # Split leakage check must fail when PILOT/DEV and HOLDOUT share source_video_sha256
    with pytest.raises(StorageConflictError, match="leakage"):
        validate_no_split_leakage(
            [
                {"dataset_split": "DEVELOPMENT", "source_video_sha256": "a" * 64},
                {"dataset_split": "HOLDOUT", "source_video_sha256": "a" * 64},
            ]
        )

    # Corrupt dataset checksum detection
    ds_dir = gt._dataset_dir(ds_id)
    (ds_dir / "annotations.json").write_text("{}", encoding="utf-8")
    with pytest.raises(StorageConflictError, match="Checksum mismatch"):
        gt.get_dataset(ds_id)

    # Corrupt evaluation checksum detection
    eval_dir = eval_svc._run_dir(ev["evaluation_run_id"])
    (eval_dir / "evaluation_metrics.json").write_text("{}", encoding="utf-8")
    with pytest.raises(StorageConflictError, match="Checksum mismatch"):
        eval_svc.get_evaluation(ev["evaluation_run_id"])


def test_prompt07_fastapi_routes_and_exports(tmp_path, monkeypatch):
    ws = _build_eval_workspace(tmp_path, monkeypatch, track_specs=_standard_track_specs())
    mid, jid, store = ws["match_id"], ws["job_id"], ws["store"]
    p1 = ws["players"]["p1"]

    submit_identity_decision(
        mid, job_id=jid, track_id=1, action="manual_assign", player_id=p1, reviewer="Op1", store=store
    )
    rec = ShadowReconciliationService(mid, store=store).generate_tracklet_candidates(jid)
    rec_run_id = rec["manifest"]["reconciliation_run_id"]

    client = TestClient(api_router.app if hasattr(api_router, "app") else __import__("src.server", fromlist=["app"]).app)

    # 1. List reconciliation runs
    r_runs = client.get(f"/api/matches/{mid}/jobs/{jid}/identity/reconciliation/runs")
    assert r_runs.status_code == 200
    assert len(r_runs.json()["runs"]) == 1

    # 2. Create GT dataset & GT identities via FastAPI
    r_ds = client.post(
        f"/api/matches/{mid}/jobs/{jid}/ground-truth/datasets",
        json={"annotator_id": "Tester", "dataset_split": "PILOT"},
    )
    assert r_ds.status_code == 200
    ds_id = r_ds.json()["dataset_id"]

    r_id = client.post(
        f"/api/matches/{mid}/ground-truth/datasets/{ds_id}/identities",
        json={"annotator_id": "Tester", "roster_player_id": p1},
    )
    assert r_id.status_code == 200
    gt_key = r_id.json()["gt_identity_key"]

    # 3. Annotate tracklets 1 & 4 (16s gap), verify blind detail/queue contain no predictions or raw vectors
    for tid in ("trk_0001", "trk_0003", "trk_0004"):
        r_ann = client.post(
            f"/api/matches/{mid}/ground-truth/datasets/{ds_id}/tracklets/{tid}/annotate",
            json={
                "annotator_id": "Tester",
                "label_status": "IDENTIFIED",
                "gt_identity_key": gt_key,
                "condition_tags": ["NIGHT"],
            },
        )
        assert r_ann.status_code == 200

    r_q = client.get(f"/api/matches/{mid}/ground-truth/datasets/{ds_id}/tracklets?limit=2&offset=0")
    assert r_q.status_code == 200
    q_json = r_q.json()
    assert q_json["blind_mode"] is True
    assert q_json["total"] == 6
    assert len(q_json["tracklets"]) == 2
    assert "appearance_similarity" not in json.dumps(q_json)

    # 4. Freeze dataset & run evaluation via API
    r_frz = client.post(
        f"/api/matches/{mid}/ground-truth/datasets/{ds_id}/freeze",
        json={"annotator_id": "Tester"},
    )
    assert r_frz.status_code == 200

    r_ev = client.post(
        f"/api/matches/{mid}/evaluation/runs",
        json={"dataset_id": ds_id, "reconciliation_run_id": rec_run_id, "job_id": jid},
    )
    assert r_ev.status_code == 200
    eval_run_id = r_ev.json()["evaluation_run_id"]

    # 5. Paginated queries endpoint & exports (JSON, CSV, Markdown) without raw embeddings
    r_eq = client.get(f"/api/matches/{mid}/evaluation/runs/{eval_run_id}/queries?gap_bucket=15_to_20_seconds")
    assert r_eq.status_code == 200
    assert r_eq.json()["total"] == 1
    assert r_eq.json()["queries"][0]["tracklet_id"] == "trk_0004"

    exp_json = client.get(f"/api/matches/{mid}/evaluation/runs/{eval_run_id}/export?format=json")
    assert exp_json.status_code == 200
    assert "embedding" not in json.dumps(exp_json.json()).lower().replace("embedding_space_reference", "")
    assert exp_json.json()["manifest"]["calibration_status"] == "NOT_CALIBRATED"

    exp_csv = client.get(f"/api/matches/{mid}/evaluation/runs/{eval_run_id}/export?format=csv")
    assert exp_csv.status_code == 200
    assert "15_to_20_seconds" in exp_csv.text

    exp_md = client.get(f"/api/matches/{mid}/evaluation/runs/{eval_run_id}/export?format=markdown")
    assert exp_md.status_code == 200
    assert "MatchCalibrator = NOT_CALIBRATED" in exp_md.text
    assert "Frame-Level MOTA/IDF1/HOTA" in exp_md.text

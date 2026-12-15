"""
Prompt 02 Verification Suite:
- Stage 5 & Stage 6 structured track lineage persistence and composition
- UNIQUE(track_id, frame_id) enforcement in AFLink, GAEC Multicut, Stage 6, and Stage 7
- Evaluator duplicate diagnostics, all-zero visibility warning, and lineage indexing
- Formal Identity Contracts (DetectionRef, TrackletRef, CanonicalPlayerRef, IdentityAssociationContract)
- FastAPI /analysis, /tracklets pagination & filtering, /tracklets/{track_id}, and /jobs/{job_id}/lineage
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.exp_det_track.postprocess.aflink import _greedy_assign_safe, run_aflink
from src.exp_det_track.postprocess.lineage import (
    DUPLICATE_TRACK_FRAME_CONFLICT,
    STAGE_5_LINEAGE_FILENAME,
    STAGE_6_LINEAGE_FILENAME,
    assert_unique_track_frame,
    check_duplicate_track_frames,
    compose_track_lineage,
    load_job_lineage,
)
from src.exp_det_track.postprocess.multicut import gaec_seeded_merge, run_multicut_merge
from src.exp_det_track.postprocess.reid_appearance import TrackAppearance
from src.identity.contracts import build_tracklet_contract
from src.pipeline.profile_resolver import resolve_identification_profile
from src.pipeline.evaluator import evaluate_tracking_outputs
from src.storage import get_local_store, reset_local_store_cache
from src.storage.schemas import JobStatus


def _make_track_df(rows: list[tuple[int, int, float, float, float, float, float, int]]) -> pd.DataFrame:
    return pd.DataFrame(
        rows,
        columns=["frame_id", "track_id", "x1", "y1", "x2", "y2", "conf", "src_det_idx"],
    ).assign(box_source="original").astype(
        {
            "frame_id": "int64",
            "track_id": "int64",
            "x1": "float32",
            "y1": "float32",
            "x2": "float32",
            "y2": "float32",
            "conf": "float32",
            "box_source": "str",
            "src_det_idx": "int64",
        }
    )[["frame_id", "track_id", "x1", "y1", "x2", "y2", "conf", "box_source", "src_det_idx"]]


def _unit_app(vec: list[float], vis: list[float]) -> TrackAppearance:
    emb = np.asarray([vec, vec], dtype=np.float32)
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    return emb, np.asarray(vis, dtype=np.float32)


class TestStage5AndStage6Lineage(unittest.TestCase):
    def test_stage5_and_stage6_end_to_end_lineage_and_s1_dedup_orphan(self):
        from src.exp_det_track import stage_5_merge_tracks, stage_6_aflink

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "exp_p02"
            ckpt.mkdir(parents=True, exist_ok=True)

            # Stage 3 forward tracks:
            # - Track 1 (frames 0..2): matched cleanly to backward track 101
            # - Track 2 (frames 10..12): unmatched forward continuation (links via AFLink to 1!)
            # - Track 3 (frames 0..1): shares (frame=0, det=0) and (frame=1, det=1) ONLY as duplicate conflict test?
            #   Keep Track 3 on its own detections (det 20..21) so Stage 3 itself is valid, and craft backward Track 103
            #   with S1 dedup: same (frame=0, det=0) as Track 1 & weaker conf -> dedup drops orphan 200001 completely!
            fwd_df = _make_track_df(
                [
                    (0, 1, 100, 100, 140, 200, 0.92, 0),
                    (1, 1, 101, 100, 141, 200, 0.93, 1),
                    (2, 1, 102, 100, 142, 200, 0.94, 2),
                    # Track 2 continues forward shortly after Track 1 ends -> AFLink target
                    (6, 2, 105, 100, 145, 200, 0.91, 5),
                    (7, 2, 106, 100, 146, 200, 0.90, 6),
                    (8, 2, 107, 100, 147, 200, 0.89, 7),
                ]
            )
            bwd_df = _make_track_df(
                [
                    # Matches Track 1 via high IoU on frames 0..2 + fills frame 3 gap
                    (0, 101, 100, 100, 140, 200, 0.90, 0),
                    (1, 101, 101, 100, 141, 200, 0.90, 1),
                    (2, 101, 102, 100, 142, 200, 0.90, 2),
                    # Unmatched backward orphan overlapping zero IoU with fwd, sharing det 0 & 1 so S1 drops orphan completely
                    (0, 103, 500, 400, 540, 500, 0.40, 0),
                    (1, 103, 500, 400, 540, 500, 0.40, 1),
                    # Unmatched surviving backward orphan (far away, distinct detections)
                    (15, 104, 600, 100, 640, 200, 0.88, 10),
                    (16, 104, 602, 100, 642, 200, 0.88, 11),
                ]
            )
            # Also an unmatched backward track whose spatial box overlaps poorly with Track 2 -> Hungarian veto/unmatched
            fwd_df[["frame_id", "track_id", "x1", "y1", "x2", "y2", "conf", "src_det_idx"]].to_parquet(
                ckpt / "stage_3_tracks_forward.parquet", index=False
            )
            bwd_df[["frame_id", "track_id", "x1", "y1", "x2", "y2", "conf", "src_det_idx"]].to_parquet(
                ckpt / "stage_4_tracks_backward.parquet", index=False
            )

            with (
                mock.patch.object(stage_5_merge_tracks, "get_checkpoint_dir", return_value=ckpt),
                mock.patch.object(stage_6_aflink, "get_checkpoint_dir", return_value=ckpt),
                mock.patch.object(stage_6_aflink, "JERSEY_MODE", True),
                mock.patch.dict(os.environ, {"SPORTSALGO_JOB_ID": "job_p02_test"}),
            ):
                stage_5_merge_tracks.run(
                    exp_id="exp_p02",
                    force_rerun=True,
                    merge_iou_thresh=0.5,
                    dedup_enabled=True,
                )

                s5_lin_path = ckpt / STAGE_5_LINEAGE_FILENAME
                self.assertTrue(s5_lin_path.is_file())
                s5_lin = json.loads(s5_lin_path.read_text(encoding="utf-8"))
                self.assertEqual(s5_lin["job_id"], "job_p02_test")
                self.assertEqual(s5_lin["stage"], "stage_5")
                # All stage_3 (1,2) and stage_4 (101,103,104) IDs must be mapped (103 mapped to None via dedup)
                self.assertEqual(s5_lin["source_to_output_map"]["stage_3:1"], 1)
                self.assertEqual(s5_lin["source_to_output_map"]["stage_4:101"], 1)
                self.assertEqual(s5_lin["source_to_output_map"]["stage_3:2"], 2)
                self.assertIsNone(s5_lin["source_to_output_map"]["stage_4:103"])
                self.assertEqual(s5_lin["source_to_output_map"]["stage_4:104"], 200002)
                self.assertTrue(
                    any(m["method"] == "unmatched_backward_orphan" and m["dedup_dropped_completely"] for m in s5_lin["merges"])
                )
                self.assertTrue(
                    any(m["method"] == "unmatched_backward_orphan" and m["output_track_id"] == 200002 for m in s5_lin["merges"])
                )

                stage_6_aflink.run(
                    exp_id="exp_p02",
                    force_rerun=True,
                    aflink_enabled=True,
                    max_gap=10,
                    max_dist_px=80.0,
                    score_thresh=0.4,
                    swin6_relink_enabled=False,
                )

            s6_lin_path = ckpt / STAGE_6_LINEAGE_FILENAME
            self.assertTrue(s6_lin_path.is_file())
            s6_df = pd.read_parquet(ckpt / "stage_6_tracks_stitched.parquet")
            self.assertEqual(check_duplicate_track_frames(s6_df)["duplicate_track_frame_groups"], 0)
            # Track 1 and Track 2 should be stitched by AFLink geom into track 1
            self.assertEqual(sorted(s6_df["track_id"].unique().tolist()), [1, 200002])

            s6_lin = json.loads(s6_lin_path.read_text(encoding="utf-8"))
            self.assertEqual(s6_lin["source_to_output_map"]["1"], 1)
            self.assertEqual(s6_lin["source_to_output_map"]["2"], 1)
            self.assertEqual(s6_lin["source_to_output_map"]["200002"], 200002)

            composed = load_job_lineage(ckpt)
            self.assertTrue(composed["lineage_available"])
            self.assertEqual(composed["tracks"][1]["stage_3_forward_ids"], [1, 2])
            self.assertEqual(composed["tracks"][1]["stage_4_backward_ids"], [101])
            self.assertEqual(composed["tracks"][200002]["stage_4_backward_ids"], [104])

            # Malformed composition check raises ValueError cleanly
            bad_s6 = dict(s6_lin)
            bad_s6["source_to_output_map"] = {"1": 1}
            with self.assertRaises(ValueError):
                compose_track_lineage(s5_lin, bad_s6)

    def test_historical_job_without_sidecars_reports_lineage_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = load_job_lineage(Path(tmp))
            self.assertFalse(res["lineage_available"])
            self.assertFalse(res["stage_5_lineage_present"])
            self.assertFalse(res["stage_6_lineage_present"])
            self.assertEqual(res["tracks"], {})


class TestDuplicateTrackFrameIntegrity(unittest.TestCase):
    def test_aflink_rejects_transitive_duplicate_track_frame_conflict(self):
        # 1. Direct _greedy_assign_safe transitive collision guard:
        # Track 1 (frames 1, 2) -> Track 2 (frames 5, 6) succeeds, whereas Track 2 -> Track 3
        # (frames 2, 8) would place frames {1, 2, 5, 6, 8} into cluster 1 and duplicate frame 2.
        track_frames = {1: {1, 2}, 2: {5, 6}, 3: {2, 8}}
        accepted, rejected = _greedy_assign_safe(
            [(0.95, 1, 2), (0.85, 2, 3)],
            track_frames=track_frames,
        )
        self.assertEqual(accepted, [(1, 2)])
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0][0], 2)
        self.assertEqual(rejected[0][1], 3)

        # 2. End-to-end run_aflink preserves UNIQUE(track_id, frame_id) with zero excess rows
        df = _make_track_df(
            [
                (1, 1, 100, 100, 130, 180, 0.9, 0),
                (2, 1, 101, 100, 131, 180, 0.9, 1),
                (6, 2, 103, 100, 133, 180, 0.9, 2),
                (7, 2, 104, 100, 134, 180, 0.9, 3),
                (7, 3, 106, 100, 136, 180, 0.9, 4),
                (8, 3, 107, 100, 137, 180, 0.9, 5),
            ]
        )
        out_df, stats = run_aflink(df, max_gap=10, max_dist_px=100.0, score_thresh=0.1)
        diag = check_duplicate_track_frames(out_df)
        self.assertEqual(diag["duplicate_track_frame_groups"], 0)
        self.assertEqual(diag["duplicate_track_frame_excess_rows"], 0)
        self.assertEqual(len(out_df), len(df))
        self.assertGreaterEqual(stats["n_accepted"], 1)

    def test_gaec_multicut_rejects_overlapping_cluster_without_dropping_rows(self):
        # Tracks 10 and 20 share frame 5 (<= NEG_GRAPH_MIN_OVERLAP=3 so cannot-link doesn't trigger),
        # yet merging them WOULD violate UNIQUE(track_id, frame_id). Multicut must reject with DUPLICATE_TRACK_FRAME_CONFLICT.
        df = _make_track_df(
            [
                (4, 10, 10, 10, 40, 80, 0.9, 0),
                (5, 10, 10, 10, 40, 80, 0.9, 1),
                (5, 20, 300, 10, 330, 80, 0.9, 2),
                (6, 20, 300, 10, 330, 80, 0.9, 3),
            ]
        )
        app = {
            10: _unit_app([1.0, 0.0], [1.0, 1.0]),
            20: _unit_app([1.0, 0.0], [1.0, 1.0]),
        }
        out_df, stats = run_multicut_merge(
            df, track_app=app, floor=0.5, neg_graph_min_overlap=3, unmasked_fallback=False
        )
        diag = check_duplicate_track_frames(out_df)
        self.assertEqual(diag["duplicate_track_frame_groups"], 0)
        self.assertEqual(len(out_df), 4)  # zero rows dropped
        self.assertEqual(sorted(out_df["track_id"].unique().tolist()), [10, 20])
        self.assertTrue(
            any(
                r.get("rejection_reason") == DUPLICATE_TRACK_FRAME_CONFLICT
                for r in stats.get("multicut_rejected_details", [])
            )
        )

    def test_stage7_refuses_corrupt_duplicate_stage6_input(self):
        from src.exp_det_track import stage_7_backfill

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "exp_corrupt"
            ckpt.mkdir(parents=True, exist_ok=True)
            corrupt_s6 = _make_track_df(
                [
                    (1, 5, 10, 10, 40, 80, 0.9, 0),
                    (1, 5, 12, 12, 42, 82, 0.85, 1),
                    (2, 5, 13, 13, 43, 83, 0.9, 2),
                ]
            )
            corrupt_s6.to_parquet(ckpt / "stage_6_tracks_stitched.parquet", index=False)
            with mock.patch.object(stage_7_backfill, "get_checkpoint_dir", return_value=ckpt):
                with self.assertRaises(RuntimeError) as ctx:
                    stage_7_backfill.run(exp_id="exp_corrupt", force_rerun=True)
            self.assertIn("DUPLICATE_TRACK_FRAME_CONFLICT", str(ctx.exception))

    def test_evaluator_reports_duplicate_and_zero_visibility_warnings_and_standard_jersey_guard(self):
        # 1. Verify Standard Jerseys safety profile stays conservative
        profile = resolve_identification_profile("Standard Jerseys", has_verified_swin6=True)
        self.assertTrue(profile.jersey_mode)
        self.assertFalse(profile.stage6_multicut_enabled)
        self.assertFalse(profile.aflink_app_lead_enabled)
        self.assertFalse(profile.reid_app_consumer_enabled)

        # 2. Verify evaluator flags duplicate (track_id, frame_id) rows + all-zero visibility + indexes lineage JSONs
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "job_eval"
            ckpt.mkdir(parents=True, exist_ok=True)
            clean_df = _make_track_df([(0, 1, 10, 10, 40, 80, 0.9, 0), (1, 1, 11, 10, 41, 80, 0.9, 1)])
            dup_df = _make_track_df(
                [
                    (0, 1, 10, 10, 40, 80, 0.9, 0),
                    (0, 1, 12, 10, 42, 80, 0.85, 1),  # 1 dup group, 1 excess row
                    (1, 1, 11, 10, 41, 80, 0.9, 2),
                ]
            )
            clean_df.to_parquet(ckpt / "stage_5_tracks_merged.parquet", index=False)
            dup_df.to_parquet(ckpt / "stage_6_tracks_stitched.parquet", index=False)
            dup_df.to_parquet(ckpt / "stage_9_final.parquet", index=False)

            emb_df = pd.DataFrame(
                {
                    "frame_id": [0, 1],
                    "det_idx": [0, 2],
                    "embed_valid": [True, True],
                    "crop_h": [120, 120],
                    "part_visibility": [[0.0] * 8, [0.0] * 8],
                }
            )
            emb_df.to_parquet(ckpt / "stage_2b_embeddings.parquet", index=False)
            s5_lin = {
                "job_id": "job_eval",
                "stage": "stage_5",
                "inputs": {
                    "stage_3": {"relative_path": "stage_3.parquet", "sha256": "0" * 64, "row_count": 2, "unique_track_count": 1},
                    "stage_4": {"relative_path": "stage_4.parquet", "sha256": "0" * 64, "row_count": 0, "unique_track_count": 0},
                },
                "output": {"relative_path": "stage_5_tracks_merged.parquet", "sha256": "0" * 64, "row_count": 2, "unique_track_count": 1},
                "merges": [
                    {
                        "output_track_id": 1,
                        "sources": [{"stage": "stage_3", "track_id": 1, "direction": "forward"}],
                        "method": "unmatched_forward",
                        "accepted": True,
                    }
                ],
                "rejected_pairs": [],
                "source_to_output_map": {"stage_3:1": 1},
            }
            s6_lin = {
                "job_id": "job_eval",
                "stage": "stage_6",
                "inputs": {
                    "stage_5": {"relative_path": "stage_5_tracks_merged.parquet", "sha256": "0" * 64, "row_count": 2, "unique_track_count": 1},
                },
                "output": {"relative_path": "stage_6_tracks_stitched.parquet", "sha256": "0" * 64, "row_count": 3, "unique_track_count": 1},
                "methods_applied": ["aflink_geometric"],
                "components": [
                    {"output_track_id": 1, "source_stage_5_track_ids": [1], "method": "singleton", "is_merged": False}
                ],
                "source_to_output_map": {"1": 1},
            }
            (ckpt / STAGE_5_LINEAGE_FILENAME).write_text(json.dumps(s5_lin), encoding="utf-8")
            (ckpt / STAGE_6_LINEAGE_FILENAME).write_text(json.dumps(s6_lin), encoding="utf-8")

            report, manifest = evaluate_tracking_outputs(
                ckpt,
                exp_id="exp_eval",
                match_id="match_eval",
                job_id="job_eval",
                fps_hint=30.0,
            )
            self.assertEqual(report["summary"]["stage_6_duplicate_track_frame_groups"], 1)
            self.assertEqual(report["summary"]["stage_6_duplicate_track_frame_excess_rows"], 1)
            self.assertEqual(report["summary"]["final_duplicate_track_frame_groups"], 1)
            self.assertFalse(report["stages"]["stage_6"]["unique_track_frame_valid"])
            self.assertTrue(report["summary"]["lineage_available"])
            self.assertTrue(report["reid_swin6"]["part_visibility_all_zero_warning"])
            self.assertEqual(report["reid_swin6"]["zero_visibility_rows"], 2)
            lineage_paths = {
                a["relative_path"]
                for a in manifest["artifacts"]
                if a.get("artifact_type") == "lineage_json"
            }
            self.assertIn(STAGE_5_LINEAGE_FILENAME, lineage_paths)
            self.assertIn(STAGE_6_LINEAGE_FILENAME, lineage_paths)


class TestIdentityContractsAndApiPagination(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._prev_root = os.environ.get("SPORTSALGO_DATA_ROOT")
        os.environ["SPORTSALGO_DATA_ROOT"] = self._tmp.name
        reset_local_store_cache()
        from src.server import app

        self.client = TestClient(app)

    def tearDown(self):
        reset_local_store_cache()
        if self._prev_root is None:
            os.environ.pop("SPORTSALGO_DATA_ROOT", None)
        else:
            os.environ["SPORTSALGO_DATA_ROOT"] = self._prev_root
        self._tmp.cleanup()

    def test_identity_contracts_preserve_null_canonical_id_until_human_verified(self):
        unverified = build_tracklet_contract(
            match_id="match_1",
            job_id="job_1",
            tracklet_id="track_0001",
            original_track_id=1,
            lifecycle_state="CANDIDATE_AVAILABLE",
            assigned_player_id="plr_cand_1",
            assigned_team_id="team_a",
            human_review_action="pending",
            rejected_candidate_ids=[],
            lineage_info=None,
            genuine_detection_count=10,
            sample_detection_refs=[{"frame_id": 0, "det_idx": 3}],
        )
        self.assertIsNone(unverified.canonical_player_id)
        self.assertIsNone(unverified.canonical_player_ref.player_id)
        self.assertFalse(unverified.confirmed)
        self.assertEqual(unverified.sample_detection_refs[0].job_id, "job_1")
        self.assertEqual(unverified.sample_detection_refs[0].det_idx, 3)

        verified = build_tracklet_contract(
            match_id="match_1",
            job_id="job_1",
            tracklet_id="track_0001",
            original_track_id=1,
            lifecycle_state="CONFIRMED",
            assigned_player_id="plr_9",
            assigned_team_id="team_a",
            human_review_action="confirm",
            rejected_candidate_ids=[],
            lineage_info={"stage_6_method": "aflink_geometric", "stage_5_track_ids": [1, 2]},
            genuine_detection_count=10,
        )
        self.assertEqual(verified.canonical_player_id, "plr_9")
        self.assertEqual(verified.canonical_player_ref.player_id, "plr_9")
        self.assertTrue(verified.confirmed)
        self.assertTrue(verified.tracklet_ref.lineage.lineage_available)

    def test_api_analysis_pagination_filters_detail_513_and_lineage_endpoint(self):
        client = self.client
        m = client.post(
            "/api/matches",
            json={
                "name": "Night Trial 513",
                "match_date": "2026-12-09",
                "venue": "Floodlight Arena",
                "team_a": "Home FC",
                "team_b": "Away FC",
                "competition_format": "League",
                "player_identification_conditions": "Standard Jerseys",
                "jersey_number_visibility": "Visible",
                "roster_available": True,
                "has_reference_images": False,
            },
        )
        self.assertEqual(m.status_code, 200)
        match_id = m.json()["match_id"]

        # Create roster + 1 player so review actions work cleanly
        roster_res = client.get(f"/api/matches/{match_id}/roster")
        self.assertEqual(roster_res.status_code, 200)
        team_a_id = roster_res.json()["teams"][0]["team_id"]

        p_res = client.post(
            f"/api/matches/{match_id}/players",
            json={"team_id": team_a_id, "player_name": "Alex #10", "jersey_number": "10", "position": "Forward"},
        )
        self.assertEqual(p_res.status_code, 200)
        player_id = p_res.json()["player"]["player_id"]

        # Create synthetic video + completed job dir with 513 Stage 9 tracks
        store = get_local_store()
        match_dir = store.matches_dir / match_id
        vid_path = match_dir / "video" / "match.mp4"
        vid_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (160, 120))
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        for _ in range(5):
            writer.write(frame)
        writer.release()

        job_id = "job_513_dec"
        store.create_job(
            match_id,
            pipeline_id="deep_eiou_swin6",
            pipeline_name="SportsAlgo Deep-EIoU + Swin6 BPBReID",
            configuration={"reid_backend": "bpbreid_swin6_candidate", "reid_sha256": "ckpt_sha_test"},
            job_id=job_id,
            status=JobStatus.COMPLETED,
            current_stage="Completed",
            progress_pct=100,
        )
        out_dir = store.get_job_output_dir(match_id, job_id)
        diag_dir = out_dir / "diagnostics"
        diag_dir.mkdir(parents=True, exist_ok=True)

        # Build 513 distinct tracks with unique (track_id, frame_id) rows matching STAGE_SCHEMAS["stage_9"]
        s9_rows = [
            {
                "frame_id": tid % 5,
                "track_id": tid,
                "x1": 20.0,
                "y1": 20.0,
                "x2": 50.0,
                "y2": 90.0,
                "conf": 0.92,
                "box_source": "original",
                "is_synthetic": False,
                "track_confidence": 0.92,
                "src_det_idx": tid,
            }
            for tid in range(1, 514)
        ]
        pd.DataFrame(s9_rows).to_parquet(out_dir / "stage_9_final.parquet", index=False)

        emb_rows = [
            {
                "frame_id": tid % 5,
                "det_idx": tid,
                "embed_valid": False,
                "embed_skip_reason": "below_min_height",
                "crop_h": 70,
                "embedding": np.zeros((6, 512), dtype=np.float32).reshape(-1),
                "part_visibility": np.zeros((6,), dtype=np.float32),
            }
            for tid in range(1, 514)
        ]
        pd.DataFrame(emb_rows).to_parquet(out_dir / "stage_2b_embeddings.parquet", index=False)

        metrics_payload = {
            "summary": {
                "forward_track_count": 805,
                "backward_track_count": 802,
                "merged_track_count": 1084,
                "stitched_track_count": 513,
                "final_track_count": 513,
                "final_mean_track_length_frames": 177.0,
                "final_duplicate_track_frame_groups": 0,
                "final_duplicate_track_frame_excess_rows": 0,
                "lineage_available": True,
            },
            "detection": {"video_fps": 30.0, "video_total_frames": 9049, "stage_1_total_detections": 85857},
            "stages": {
                "stage_3": {"unique_tracks": 805},
                "stage_4": {"unique_tracks": 802},
                "stage_5": {"unique_tracks": 1084},
                "stage_6": {"unique_tracks": 513, "unique_track_frame_valid": True},
                "stage_9": {"unique_tracks": 513, "total_rows": 513, "unique_track_frame_valid": True},
            },
            "reid_swin6": {"coverage_pct": 95.2},
        }
        (diag_dir / "tracking_metrics.json").write_text(json.dumps(metrics_payload), encoding="utf-8")
        (out_dir / "pipeline_manifest.json").write_text(
            json.dumps({"pipeline_id": "deep_eiou_swin6", "reid_backend": "bpbreid_swin6_candidate", "reid_sha256": "ckpt_sha_test", "artifacts": []}),
            encoding="utf-8",
        )

        # Minimal valid Stage 5 + Stage 6 lineage manifests covering track 1..513
        s5_lin = {
            "job_id": job_id,
            "stage": "stage_5",
            "inputs": {
                "stage_3": {"relative_path": "stage_3.parquet", "sha256": "0" * 64, "row_count": 513, "unique_track_count": 513},
                "stage_4": {"relative_path": "stage_4.parquet", "sha256": "0" * 64, "row_count": 0, "unique_track_count": 0},
            },
            "output": {"relative_path": "stage_5.parquet", "sha256": "0" * 64, "row_count": 513, "unique_track_count": 513},
            "merges": [
                {
                    "output_track_id": tid,
                    "sources": [{"stage": "stage_3", "track_id": tid, "direction": "forward"}],
                    "method": "unmatched_forward",
                    "accepted": True,
                }
                for tid in range(1, 514)
            ],
            "rejected_pairs": [],
            "source_to_output_map": {f"stage_3:{tid}": tid for tid in range(1, 514)},
        }
        s6_lin = {
            "job_id": job_id,
            "stage": "stage_6",
            "inputs": {
                "stage_5": {"relative_path": "stage_5.parquet", "sha256": "0" * 64, "row_count": 513, "unique_track_count": 513},
            },
            "output": {"relative_path": "stage_6.parquet", "sha256": "0" * 64, "row_count": 513, "unique_track_count": 513},
            "methods_applied": ["aflink_geometric"],
            "components": [
                {"output_track_id": tid, "source_stage_5_track_ids": [tid], "method": "singleton", "is_merged": False}
                for tid in range(1, 514)
            ],
            "source_to_output_map": {str(tid): tid for tid in range(1, 514)},
        }
        (out_dir / STAGE_5_LINEAGE_FILENAME).write_text(json.dumps(s5_lin), encoding="utf-8")
        (out_dir / STAGE_6_LINEAGE_FILENAME).write_text(json.dumps(s6_lin), encoding="utf-8")

        # Skip store.upsert_job block (created via store.create_job above)

        # State A: CV finished (513), identity uninitialized -> /analysis & /tracklets agree explicitly
        a_res = client.get(f"/api/matches/{match_id}/analysis")
        self.assertEqual(a_res.status_code, 200)
        self.assertEqual(a_res.json()["total_tracklets"], 513)
        self.assertFalse(a_res.json()["identity_initialized"])
        self.assertTrue(a_res.json()["lineage_available"])

        t_uninit = client.get(f"/api/matches/{match_id}/tracklets")
        self.assertEqual(t_uninit.status_code, 200)
        self.assertFalse(t_uninit.json()["initialized"])
        self.assertEqual(t_uninit.json()["total"], 0)
        self.assertEqual(t_uninit.json()["tracklets"], [])

        # Generate identity index (skip crop extraction for fast unit test!)
        g_res = client.post(
            f"/api/matches/{match_id}/identity/generate",
            json={"job_id": job_id, "extract_crops": False, "sync": True},
        )
        self.assertEqual(g_res.status_code, 200)
        self.assertEqual(g_res.json()["manifest"]["counts"]["tracklets"], 513)

        # Now /analysis says identity_initialized=True and /tracklets paginates cleanly across 513 tracks
        a_after = client.get(f"/api/matches/{match_id}/analysis").json()
        self.assertTrue(a_after["identity_initialized"])

        p1 = client.get(f"/api/matches/{match_id}/tracklets?limit=50&offset=0").json()
        self.assertTrue(p1["initialized"])
        self.assertEqual(p1["total"], 513)
        self.assertEqual(len(p1["tracklets"]), 50)
        self.assertEqual(p1["tracklets"][0]["track_id"], 1)
        self.assertIsNone(p1["tracklets"][0]["canonical_player_id"])
        self.assertIn("tracklet_ref", p1["tracklets"][0])
        self.assertIn("identity_contract", p1["tracklets"][0])
        self.assertTrue(p1["tracklets"][0]["lineage"]["lineage_available"])

        p_last = client.get(f"/api/matches/{match_id}/tracklets?limit=50&offset=500").json()
        self.assertEqual(p_last["total"], 513)
        self.assertEqual(len(p_last["tracklets"]), 13)
        self.assertEqual(p_last["tracklets"][-1]["track_id"], 513)

        # Direct detail lookup for track 513 MUST succeed despite > 500
        d_513 = client.get(f"/api/matches/{match_id}/tracklets/513")
        self.assertEqual(d_513.status_code, 200)
        self.assertEqual(d_513.json()["track_id"], 513)
        self.assertEqual(d_513.json()["tracklet_ref"]["source_track_id"], 513)

        # Apply review actions covering DEFERRED, MANUALLY_ASSIGNED, UNKNOWN, REJECTED, and check filters
        self.assertEqual(
            client.post(
                f"/api/matches/{match_id}/reviews",
                json={"track_id": 510, "job_id": job_id, "action": "defer", "reviewer": "QA"},
            ).status_code,
            200,
        )
        self.assertEqual(
            client.post(
                f"/api/matches/{match_id}/reviews",
                json={"track_id": 511, "job_id": job_id, "action": "manual_assign", "assigned_player_id": player_id, "reviewer": "QA"},
            ).status_code,
            200,
        )
        self.assertEqual(
            client.post(
                f"/api/matches/{match_id}/reviews",
                json={"track_id": 512, "job_id": job_id, "action": "mark_unknown", "reviewer": "QA"},
            ).status_code,
            200,
        )

        f_def = client.get(f"/api/matches/{match_id}/tracklets?lifecycle_state=DEFERRED").json()
        self.assertEqual([t["track_id"] for t in f_def["tracklets"]], [510])

        f_man = client.get(f"/api/matches/{match_id}/tracklets?lifecycle_state=MANUALLY_ASSIGNED").json()
        self.assertEqual([t["track_id"] for t in f_man["tracklets"]], [511])
        self.assertEqual(f_man["tracklets"][0]["canonical_player_id"], player_id)

        f_unk = client.get(f"/api/matches/{match_id}/tracklets?review_status=mark_unknown").json()
        self.assertEqual([t["track_id"] for t in f_unk["tracklets"]], [512])
        f_unk_legacy = client.get(f"/api/matches/{match_id}/tracklets?review_status=unresolved").json()
        self.assertEqual([t["track_id"] for t in f_unk_legacy["tracklets"]], [512])

        # Lineage endpoint check
        lin_res = client.get(f"/api/matches/{match_id}/jobs/{job_id}/lineage")
        self.assertEqual(lin_res.status_code, 200)
        lin_json = lin_res.json()
        self.assertTrue(lin_json["lineage_available"])
        self.assertEqual(lin_json["tracks"]["513"]["stage_3_forward_ids"], [513])


if __name__ == "__main__":
    unittest.main()

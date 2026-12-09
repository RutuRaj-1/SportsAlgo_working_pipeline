"""Comprehensive Prompt 05 integration, config, Deep-EIoU, recovery & E2E GPU tests."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.exp_det_track.contracts.config_schema import DeepEIoUTrackerConfig
from src.exp_det_track.contracts.schemas import DetectionRecord
from src.exp_det_track.tracker.deep_eiou import DeepEIoUTracker
from src.pipeline import (
    build_effective_job_config,
    enumerate_detector_checkpoints,
    enumerate_reid_checkpoints,
    evaluate_tracking_outputs,
    get_pipeline_runner,
    reset_pipeline_runner_for_tests,
    resolve_identification_profile,
)
from src.preprocessing import get_input_runner
from src.storage import LocalStorageService, get_local_store, reset_local_store_cache
from src.storage.schemas import JobStatus

REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_VIDEO_SRC = REPO_ROOT / "Video Testing (Yolo Versions)" / "Video_Testing_Day.mp4"
TEST_DETECTOR = REPO_ROOT / "Video Testing (Yolo Versions)" / "Models" / "YOLO26m" / "yolo26m.pt"
TEST_SWIN6 = REPO_ROOT / "models" / "reid" / "swin6_from_test2_220294995.pth.tar"


def _make_dummy_mp4_bytes(frames: int = 12) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "dummy.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        w = cv2.VideoWriter(str(p), fourcc, 25.0, (320, 240))
        for i in range(frames):
            img = np.zeros((240, 320, 3), dtype=np.uint8)
            cv2.rectangle(img, (20 + i * 5, 50), (60 + i * 5, 170), (0, 220, 80), -1)
            w.write(img)
        w.release()
        return p.read_bytes()


def _make_real_excerpt_bytes(frames: int = 45, start_frame: int = 300) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "excerpt.mp4"
        cap = cv2.VideoCapture(str(TEST_VIDEO_SRC))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for _ in range(frames):
            ok, frm = cap.read()
            if not ok:
                break
            writer.write(frm)
        writer.release()
        cap.release()
        return p.read_bytes()


def _make_invalid_jpeg_bytes() -> bytes:
    return b"PNG_FAKE_WRONG_BYTES"


def _make_valid_jpeg_bytes() -> bytes:
    img = np.full((64, 64, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


class TestPipelineConfigAndRegistry(unittest.TestCase):
    def test_identification_condition_matrix_safety(self):
        # Standard Jerseys MUST enforce JERSEY_MODE=True and disable appearance linking/multicut
        std_prof = resolve_identification_profile("Standard Jerseys", has_verified_swin6=True)
        self.assertTrue(std_prof.jersey_mode)
        self.assertTrue(std_prof.reid_embed_recommended)
        self.assertFalse(std_prof.reid_app_consumer_enabled)
        self.assertFalse(std_prof.aflink_app_lead_enabled)
        self.assertFalse(std_prof.stage6_multicut_enabled)

        # Training Bibs permits V1 mismatch veto only
        bib_prof = resolve_identification_profile("Training Bibs", has_verified_swin6=True)
        self.assertFalse(bib_prof.jersey_mode)
        self.assertTrue(bib_prof.reid_app_consumer_enabled)
        self.assertFalse(bib_prof.aflink_app_lead_enabled)
        self.assertFalse(bib_prof.stage6_multicut_enabled)

        # Mixed Equipment remains conservative (JERSEY_MODE=True)
        mix_prof = resolve_identification_profile("Mixed Equipment", has_verified_swin6=True)
        self.assertTrue(mix_prof.jersey_mode)
        self.assertFalse(mix_prof.aflink_app_lead_enabled)

        # No Standard Kit unlocks V1 + G1 + Multicut
        casual_prof = resolve_identification_profile("No Standard Kit", has_verified_swin6=True)
        self.assertFalse(casual_prof.jersey_mode)
        self.assertTrue(casual_prof.reid_app_consumer_enabled)
        self.assertTrue(casual_prof.aflink_app_lead_enabled)
        self.assertTrue(casual_prof.stage6_multicut_enabled)

        # Unknown condition is strictly geometric-only
        unk_prof = resolve_identification_profile("Unknown", has_verified_swin6=True)
        self.assertTrue(unk_prof.jersey_mode)
        self.assertFalse(unk_prof.reid_embed_recommended)

        # BoostTrack++ disables Swin6 regardless of condition
        bt_prof = resolve_identification_profile("No Standard Kit", has_verified_swin6=True, pipeline_id="yolo_boosttrack")
        self.assertFalse(bt_prof.reid_embed_recommended)
        self.assertFalse(bt_prof.appearance_association_enabled)

    def test_strict_validation_and_checkpoint_lookup(self):
        detectors = enumerate_detector_checkpoints()
        reids = enumerate_reid_checkpoints()
        self.assertGreater(len(detectors), 0)
        self.assertGreater(len(reids), 0)

        # Unknown config key must fail loudly
        with self.assertRaises(ValidationError):
            build_effective_job_config(
                pipeline_id="deep_eiou_swin6",
                match_id="m_x",
                identification_condition="Standard Jerseys",
                input_analysis_id="ana_1",
                active_video_relative_path="matches/m_x/video/v.mp4",
                source_video_sha256="abc",
                output_dir_abs="C:/nonexistent",
                raw_parameters={"made_up_param": 123},
            )

        # Unsupported smoothing method must fail loudly
        with self.assertRaises(ValidationError):
            build_effective_job_config(
                pipeline_id="deep_eiou_swin6",
                match_id="m_x",
                identification_condition="Standard Jerseys",
                input_analysis_id="ana_1",
                active_video_relative_path="matches/m_x/video/v.mp4",
                source_video_sha256="abc",
                output_dir_abs="C:/nonexistent",
                raw_parameters={"smoothing_method": "rts"},
            )

        # Non-32-aligned img_size must fail loudly
        with self.assertRaises(ValidationError):
            build_effective_job_config(
                pipeline_id="deep_eiou_swin6",
                match_id="m_x",
                identification_condition="Standard Jerseys",
                input_analysis_id="ana_1",
                active_video_relative_path="matches/m_x/video/v.mp4",
                source_video_sha256="abc",
                output_dir_abs="C:/nonexistent",
                raw_parameters={"img_size": 650},
            )

        # Missing detector path raises FileNotFoundError loudly
        with self.assertRaises(FileNotFoundError):
            build_effective_job_config(
                pipeline_id="deep_eiou_swin6",
                match_id="m_x",
                identification_condition="Standard Jerseys",
                input_analysis_id="ana_1",
                active_video_relative_path="matches/m_x/video/v.mp4",
                source_video_sha256="abc",
                output_dir_abs="C:/nonexistent",
                raw_parameters={"detector_model_path": "models/nonexistent_yolo.pt"},
            )


class TestDeepEIoUTentativeGraceUnit(unittest.TestCase):
    def test_tentative_max_misses_behavior(self):
        det = [
            DetectionRecord(
                sequence_id="seq",
                frame_id=0,
                det_idx=0,
                x1=100.0,
                y1=100.0,
                x2=140.0,
                y2=200.0,
                detector_confidence=0.75,
                source_video_hash="h",
            )
        ]

        # Default behavior (tentative_max_misses=0): 1 missed frame removes tentative track
        t0 = DeepEIoUTracker(config=DeepEIoUTrackerConfig(min_hits=2, tentative_max_misses=0))
        t0.update(det, frame_id=0)
        self.assertEqual(len(t0.tentative_stracks), 1)
        t0.update([], frame_id=1)
        self.assertEqual(len(t0.tentative_stracks), 0)

        # Grace behavior (tentative_max_misses=1): survives 1 miss and confirms on frame 2
        t1 = DeepEIoUTracker(config=DeepEIoUTrackerConfig(min_hits=2, tentative_max_misses=1))
        t1.update(det, frame_id=0)
        self.assertEqual(len(t1.tentative_stracks), 1)
        t1.update([], frame_id=1)
        self.assertEqual(len(t1.tentative_stracks), 1)
        det2 = [
            DetectionRecord(
                sequence_id="seq",
                frame_id=2,
                det_idx=0,
                x1=101.0,
                y1=100.0,
                x2=141.0,
                y2=200.0,
                detector_confidence=0.75,
                source_video_hash="h",
            )
        ]
        out = t1.update(det2, frame_id=2)
        self.assertEqual(len(out), 1)
        self.assertEqual(len(t1.tracked_stracks), 1)


class TestEvaluatorUnit(unittest.TestCase):
    def test_parquet_evaluator_and_no_gt_claims(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            pd.DataFrame(
                [
                    {"frame_id": 0, "det_idx": 0, "x1": 10.0, "y1": 20.0, "x2": 50.0, "y2": 140.0, "conf": 0.8},
                    {"frame_id": 1, "det_idx": 0, "x1": 12.0, "y1": 20.0, "x2": 52.0, "y2": 140.0, "conf": 0.78},
                ]
            ).to_parquet(out_dir / "stage_1_detections.parquet", index=False)
            pd.DataFrame(
                [
                    {"frame_id": 0, "det_idx": 0, "x1": 10.0, "y1": 20.0, "x2": 50.0, "y2": 140.0, "conf": 0.8, "nms_kept": True},
                    {"frame_id": 1, "det_idx": 0, "x1": 12.0, "y1": 20.0, "x2": 52.0, "y2": 140.0, "conf": 0.78, "nms_kept": True},
                ]
            ).to_parquet(out_dir / "stage_2_nms_detections.parquet", index=False)
            pd.DataFrame(
                [
                    {"frame_id": 0, "det_idx": 0, "embedding": np.zeros(3072, dtype=np.float32), "part_visibility": np.ones(6, dtype=np.float32), "embed_valid": True, "embed_skip_reason": "ok"},
                    {"frame_id": 1, "det_idx": 0, "embedding": None, "part_visibility": None, "embed_valid": False, "embed_skip_reason": "blur_or_small"},
                ]
            ).to_parquet(out_dir / "stage_2b_embeddings.parquet", index=False)
            pd.DataFrame(
                [
                    {"frame_id": 0, "track_id": 1, "x1": 10.0, "y1": 20.0, "x2": 50.0, "y2": 140.0, "conf": 0.8, "is_synthetic": False, "box_source": "real", "track_confidence": 0.8, "src_det_idx": 0},
                    {"frame_id": 1, "track_id": 1, "x1": 12.0, "y1": 20.0, "x2": 52.0, "y2": 140.0, "conf": 0.78, "is_synthetic": False, "box_source": "real", "track_confidence": 0.79, "src_det_idx": 0},
                ]
            ).to_parquet(out_dir / "stage_9_final.parquet", index=False)

            metrics, manifest = evaluate_tracking_outputs(
                out_dir,
                exp_id="exp_u",
                match_id="m_u",
                job_id="j_u",
                stage_timings_sec={"stage_1": 0.5, "stage_9": 0.1},
                peak_vram_mb=512.0,
                fps_hint=30.0,
            )
            self.assertFalse(metrics["evaluation_integrity"]["ground_truth_metrics_available"])
            self.assertEqual(metrics["summary"]["final_track_count"], 1)
            self.assertEqual(metrics["reid_swin6"]["valid_embeddings"], 1)
            self.assertEqual(metrics["reid_swin6"]["coverage_pct"], 50.0)
            self.assertEqual(metrics["reid_swin6"]["appearance_starved_final_tracks"], 0)
            self.assertTrue((out_dir / "pipeline_manifest.json").is_file())
            self.assertGreaterEqual(len(manifest["artifacts"]), 5)


class TestApiReadinessGatesAndRecovery(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._prev_root = os.environ.get("SPORTSALGO_DATA_ROOT")
        os.environ["SPORTSALGO_DATA_ROOT"] = self._tmp.name
        reset_local_store_cache()
        reset_pipeline_runner_for_tests(wait=True)
        from src.server import app

        self.client = TestClient(app)
        self.store = get_local_store()

    def tearDown(self):
        reset_pipeline_runner_for_tests(wait=True)
        reset_local_store_cache()
        if self._prev_root is None:
            os.environ.pop("SPORTSALGO_DATA_ROOT", None)
        else:
            os.environ["SPORTSALGO_DATA_ROOT"] = self._prev_root
        self._tmp.cleanup()

    def test_readiness_gates_staleness_and_crash_recovery(self):
        c = self.client
        m = c.post(
            "/api/matches",
            json={
                "name": "Gate FC vs Check United",
                "match_date": "2026-12-05",
                "team_a": "Gate FC",
                "team_b": "Check United",
                "competition_format": "League",
                "player_identification_conditions": "Standard Jerseys",
            },
        ).json()
        m_id = m["match_id"]

        # Upload real tiny MP4
        v_bytes = _make_dummy_mp4_bytes(10)
        up = c.post(f"/api/matches/{m_id}/video", files={"video": ("tiny.mp4", v_bytes, "video/mp4")})
        self.assertEqual(up.status_code, 200)

        # Missing input analysis -> 400
        r_missing = c.post(f"/api/matches/{m_id}/process", json={"pipeline_id": "deep_eiou_swin6"})
        self.assertEqual(r_missing.status_code, 400)

        # Upload corrupt JPEG -> triggers NEEDS_OPERATOR_REVIEW after analysis
        c.post(
            f"/api/matches/{m_id}/reference-images",
            data={"category": "Jersey front photographs", "team": "Gate FC"},
            files={"file": ("good.jpg", _make_valid_jpeg_bytes(), "image/jpeg")},
        )
        # Upload valid-extension wrong-content PNG/bytes bypassing upload check? Wait: /reference-images rejects fake bytes at upload time!
        # Instead save a corrupt file directly in store to simulate post-upload disk corruption for NEEDS_OPERATOR_REVIEW.
        ref_bad = self.store.save_reference_image(
            m_id, original_filename="corrupt.jpg", content=_make_valid_jpeg_bytes(), category="Jersey back photographs", team="Gate FC"
        )
        abs_bad = self.store.safe_resolve(ref_bad.relative_path)
        abs_bad.write_bytes(b"corrupted_disk_bytes")
        ana = c.post(f"/api/matches/{m_id}/input-analysis", json={"sync": True}).json()["analysis"]
        self.assertEqual(ana["readiness"]["state"], "NEEDS_OPERATOR_REVIEW")

        # Without acknowledge_warnings -> 400
        r_no_ack = c.post(f"/api/matches/{m_id}/process", json={"pipeline_id": "deep_eiou_swin6"})
        self.assertEqual(r_no_ack.status_code, 400)

        # Mutate operator notes -> STALE analysis -> POST /process must reject with 409!
        c.put(f"/api/matches/{m_id}/knowledge", json={"operator_notes": "Modified kit detail after analysis"})
        r_stale = c.post(f"/api/matches/{m_id}/process", json={"pipeline_id": "deep_eiou_swin6"})
        self.assertEqual(r_stale.status_code, 409)

        # Simulate crashed RUNNING cv_pipeline job -> restart recovery marks it FAILED cleanly
        crashed = self.store.create_job(
            m_id,
            pipeline_id="deep_eiou_swin6",
            pipeline_name="Deep-EIoU",
            configuration={},
            job_type="cv_pipeline",
            status=JobStatus.RUNNING,
            current_stage="Stage 3: Forward Tracking",
        )
        self.store.update_match(m_id, status="running")
        recovered = self.store.recover_interrupted_jobs(job_types={"input_analysis", "cv_pipeline"})
        self.assertEqual(len(recovered), 1)
        recovered_job = self.store.get_job(crashed.job_id, match_id=m_id)
        self.assertEqual(recovered_job["status"], "failed")
        self.assertIn("restart", recovered_job["error_message"].lower())
        self.assertEqual(self.store.get_match(m_id).status, "failed")

    def test_annotated_video_config_and_on_demand_endpoint(self):
        cfg_default = build_effective_job_config(
            pipeline_id="deep_eiou_swin6",
            match_id="m_cfg",
            identification_condition="Standard Jerseys",
            input_analysis_id="ana_cfg",
            active_video_relative_path="matches/m_cfg/input/video/original_video.mp4",
            source_video_sha256="abc",
            output_dir_abs="C:/nonexistent",
        )
        self.assertEqual(cfg_default.env_overrides["RENDER_ANNOTATED_VIDEO"], "1")
        self.assertTrue(cfg_default.parameters_snapshot["render_annotated_video"])

        cfg_disabled = build_effective_job_config(
            pipeline_id="deep_eiou_swin6",
            match_id="m_cfg",
            identification_condition="Standard Jerseys",
            input_analysis_id="ana_cfg",
            active_video_relative_path="matches/m_cfg/input/video/original_video.mp4",
            source_video_sha256="abc",
            output_dir_abs="C:/nonexistent",
            raw_parameters={"render_annotated_video": False},
        )
        self.assertEqual(cfg_disabled.env_overrides["RENDER_ANNOTATED_VIDEO"], "0")
        self.assertFalse(cfg_disabled.parameters_snapshot["render_annotated_video"])

        c = self.client
        m = c.post(
            "/api/matches",
            json={
                "name": "Overlay Test Match",
                "match_date": "2026-12-09",
                "team_a": "Alpha",
                "team_b": "Beta",
                "competition_format": "League",
                "player_identification_conditions": "Standard Jerseys",
            },
        ).json()
        m_id = m["match_id"]
        v_bytes = _make_dummy_mp4_bytes(6)
        self.assertEqual(
            c.post(f"/api/matches/{m_id}/video", files={"video": ("tiny.mp4", v_bytes, "video/mp4")}).status_code,
            200,
        )

        job = self.store.create_job(
            m_id,
            pipeline_id="deep_eiou_swin6",
            pipeline_name="SportsAlgo Deep-EIoU + Swin6 BPBReID",
            configuration={},
            job_type="cv_pipeline",
            status=JobStatus.COMPLETED,
            current_stage="Completed",
        )
        out_dir = self.store.get_job_output_dir(m_id, job.job_id)
        pd.DataFrame(
            [
                {
                    "frame_id": 0,
                    "track_id": 12,
                    "x1": 20.0,
                    "y1": 50.0,
                    "x2": 60.0,
                    "y2": 170.0,
                    "conf": 0.9,
                    "track_confidence": 0.92,
                    "is_synthetic": False,
                    "box_source": "real",
                },
                {
                    "frame_id": 1,
                    "track_id": 12,
                    "x1": 25.0,
                    "y1": 50.0,
                    "x2": 65.0,
                    "y2": 170.0,
                    "conf": 0.88,
                    "track_confidence": 0.92,
                    "is_synthetic": False,
                    "box_source": "real",
                },
            ]
        ).to_parquet(out_dir / "stage_9_final.parquet", index=False)
        evaluate_tracking_outputs(
            out_dir,
            exp_id=f"exp_{m_id}",
            match_id=m_id,
            job_id=job.job_id,
            fps_hint=25.0,
        )

        before_an = c.get(f"/api/matches/{m_id}/analysis").json()
        self.assertFalse(before_an["annotated_video"]["available"])

        gen = c.post(f"/api/matches/{m_id}/jobs/{job.job_id}/annotated-video")
        self.assertEqual(gen.status_code, 200, gen.text)
        gen_body = gen.json()
        self.assertTrue(gen_body["generated"])
        self.assertTrue(gen_body["annotated_video"]["available"])
        self.assertGreater(gen_body["annotated_video"]["size_bytes"], 0)

        again = c.post(f"/api/matches/{m_id}/jobs/{job.job_id}/annotated-video").json()
        self.assertFalse(again["generated"])

        after_an = c.get(f"/api/matches/{m_id}/analysis").json()
        self.assertTrue(after_an["annotated_video"]["available"])
        self.assertEqual(
            c.get(after_an["annotated_video"]["download_url"]).status_code,
            200,
        )
        self.assertEqual(
            c.get(after_an["annotated_video"]["stream_url"]).status_code,
            200,
        )


class TestLiveGpuPipelineE2E(unittest.TestCase):
    @unittest.skipUnless(TEST_VIDEO_SRC.is_file() and TEST_DETECTOR.is_file() and TEST_SWIN6.is_file(), "Local GPU checkpoints/video missing")
    def test_end_to_end_real_gpu_execution_and_duplicate_guard(self):
        with tempfile.TemporaryDirectory() as td:
            prev_root = os.environ.get("SPORTSALGO_DATA_ROOT")
            os.environ["SPORTSALGO_DATA_ROOT"] = td
            reset_local_store_cache()
            reset_pipeline_runner_for_tests(wait=True)
            try:
                from src.server import app

                client = TestClient(app)
                m = client.post(
                    "/api/matches",
                    json={
                        "name": "E2E GPU Match",
                        "match_date": "2026-12-05",
                        "team_a": "Home FC",
                        "team_b": "Away FC",
                        "competition_format": "League",
                        "player_identification_conditions": "Standard Jerseys",
                    },
                ).json()
                m_id = m["match_id"]

                excerpt = _make_real_excerpt_bytes(frames=45, start_frame=300)
                v_up = client.post(f"/api/matches/{m_id}/video", files={"video": ("e2e_45f.mp4", excerpt, "video/mp4")})
                self.assertEqual(v_up.status_code, 200)

                ana = client.post(f"/api/matches/{m_id}/input-analysis", json={"sync": True})
                self.assertEqual(ana.status_code, 200)

                proc = client.post(
                    f"/api/matches/{m_id}/process",
                    json={
                        "pipeline_id": "deep_eiou_swin6",
                        "parameters": {
                            "detector_model_path": "Video Testing (Yolo Versions)/Models/YOLO26m/yolo26m.pt",
                            "reid_backend": "bpbreid_swin6_candidate",
                            "conf_threshold": 0.35,
                            "player_conf": 0.35,
                        },
                    },
                )
                self.assertEqual(proc.status_code, 200)
                job_id = proc.json()["job_id"]

                # Second concurrent trigger for same match must return 409 busy
                dup = client.post(f"/api/matches/{m_id}/process", json={"pipeline_id": "deep_eiou_swin6"})
                self.assertEqual(dup.status_code, 409)

                get_pipeline_runner().wait_for_job(job_id, timeout=180)

                job_detail = client.get(f"/api/jobs/{job_id}").json()
                self.assertEqual(job_detail["status"], "completed", msg=job_detail.get("error_message"))

                context_resp = client.get(f"/api/matches/{m_id}/jobs/{job_id}/context-snapshots")
                self.assertEqual(context_resp.status_code, 200)
                context = context_resp.json()
                self.assertTrue(context["initialized"])
                self.assertEqual(context["total"], 1)
                self.assertEqual(context["snapshots"][0]["frame_id"], 0)
                self.assertEqual(client.get(context["snapshots"][0]["url"]).status_code, 200)

                ev_resp = client.get(f"/api/matches/{m_id}/jobs/{job_id}/events")
                self.assertEqual(ev_resp.status_code, 200)
                self.assertGreaterEqual(len(ev_resp.json()), 8)

                man_resp = client.get(f"/api/matches/{m_id}/jobs/{job_id}/manifest").json()
                self.assertIsNotNone(man_resp["manifest"])
                self.assertIsNotNone(man_resp["tracking_metrics"])
                self.assertFalse(man_resp["tracking_metrics"]["evaluation_integrity"]["ground_truth_metrics_available"])

                out_resp = client.get(f"/api/matches/{m_id}/outputs").json()
                self.assertEqual(len(out_resp["outputs"]), 1)
                self.assertTrue(out_resp["outputs"][0]["has_manifest"])

                an_resp = client.get(f"/api/matches/{m_id}/analysis").json()
                self.assertGreater(an_resp["total_detections"], 0)
                self.assertGreater(an_resp["total_tracklets"], 0)
                self.assertFalse(an_resp["scientific_integrity"]["ground_truth_labels_available"])
            finally:
                reset_pipeline_runner_for_tests(wait=True)
                reset_local_store_cache()
                if prev_root is None:
                    os.environ.pop("SPORTSALGO_DATA_ROOT", None)
                else:
                    os.environ["SPORTSALGO_DATA_ROOT"] = prev_root


if __name__ == "__main__":
    unittest.main()

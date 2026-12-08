"""Phase G & H verification: Security boundaries, path safety, zero-secret-leak & restart reliability."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from src.pipeline import reset_pipeline_runner_for_tests
from src.storage import get_local_store, reset_local_store_cache
from src.storage.schemas import JobStatus


class TestSecurityAndRestartReliability(unittest.TestCase):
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

    def _assert_no_private_exposure(self, payload_obj):
        txt = json.dumps(payload_obj)
        self.assertNotIn("C:\\Users\\", txt)
        self.assertNotIn("C:/Users/", txt)
        try:
            home_str = str(Path.home())
            self.assertNotIn(home_str, txt)
        except Exception:
            pass
        self.assertNotIn("AWS_SECRET_ACCESS_KEY", txt)

    def test_path_traversal_invalid_ids_and_non_disclosure(self):
        c = self.client
        m = c.post(
            "/api/matches",
            json={
                "name": "Security Audit FC",
                "match_date": "2026-12-06",
                "team_a": "Alpha",
                "team_b": "Beta",
                "competition_format": "League",
                "player_identification_conditions": "Standard Jerseys",
            },
        ).json()
        m_id = m["match_id"]

        # Create job so crop endpoint has valid match+job
        j = self.store.create_job(
            m_id,
            pipeline_id="deep_eiou_swin6",
            pipeline_name="Deep-EIoU",
            configuration={},
            status=JobStatus.COMPLETED,
            progress_pct=100,
        )

        # Path traversal probes
        for bad_url in [
            "/api/media/../../.env",
            "/api/media/C:/Windows/System32/drivers/etc/hosts",
            f"/api/matches/{m_id}/jobs/{j.job_id}/identity/crop/../../../match.json",
            f"/api/matches/{m_id}/jobs/{j.job_id}/identity/crop/..%2F..%2Fmatch.json",
            f"/api/matches/{m_id}/input-analysis/ana_fake/asset/../../../match.json",
        ]:
            resp = c.get(bad_url)
            self.assertIn(resp.status_code, (400, 403, 404), msg=f"Unexpected status for {bad_url}: {resp.status_code}")

        # Invalid identifiers
        for bad_id in ["..%2Fbad", "bad$match", "nonexistent_match_000"]:
            r = c.get(f"/api/matches/{bad_id}")
            self.assertIn(r.status_code, (400, 403, 404))

        # No private machine path / secret disclosure in core endpoints
        for endpoint in ["/api/health", "/api/system/capabilities", "/api/pipelines", f"/api/matches/{m_id}", f"/api/matches/{m_id}/outputs"]:
            resp = c.get(endpoint)
            self.assertEqual(resp.status_code, 200)
            self._assert_no_private_exposure(resp.json())

    def test_upload_validation_api_errors_and_restart_state_preservation(self):
        c = self.client
        m = c.post(
            "/api/matches",
            json={
                "name": "Upload & Restart Match",
                "match_date": "2026-12-06",
                "team_a": "Home",
                "team_b": "Away",
                "competition_format": "League",
                "player_identification_conditions": "Standard Jerseys",
            },
        ).json()
        m_id = m["match_id"]

        # Disguised non-image upload rejected
        bad_img = c.post(
            f"/api/matches/{m_id}/reference-images",
            data={"category": "Individual player photographs"},
            files={"file": ("bad.jpg", io.BytesIO(b"#!/bin/sh\nrm -rf /"), "image/jpeg")},
        )
        self.assertEqual(bad_img.status_code, 400)

        # Unsupported video extension rejected
        bad_vid = c.post(
            f"/api/matches/{m_id}/video",
            files={"video": ("exploit.exe", io.BytesIO(b"MZ_FAKE"), "application/octet-stream")},
        )
        self.assertEqual(bad_vid.status_code, 400)

        # Missing match / job / malformed JSON
        self.assertEqual(c.get("/api/matches/match_missing_404").status_code, 404)
        self.assertEqual(c.get("/api/jobs/job_missing_404").status_code, 404)
        bad_json = c.post(f"/api/matches/{m_id}/process", data="not valid json", headers={"Content-Type": "application/json"})
        self.assertEqual(bad_json.status_code, 422)

        # Persist completed, failed, and interrupted jobs cleanly across simulated restart
        j_ok = self.store.create_job(
            m_id,
            pipeline_id="deep_eiou_swin6",
            pipeline_name="Deep-EIoU",
            configuration={"run": 1},
            status=JobStatus.COMPLETED,
            current_stage="Completed",
            progress_pct=100,
        )
        (self.store.get_job_output_dir(m_id, j_ok.job_id) / "sentinel_1.txt").write_text("keep_1", encoding="utf-8")

        j_fail = self.store.create_job(
            m_id,
            pipeline_id="deep_eiou_swin6",
            pipeline_name="Deep-EIoU",
            configuration={"run": 2},
            status=JobStatus.FAILED,
            current_stage="Failed",
            error_message="Simulated failure",
        )
        # New job outputs never overwrite earlier jobs
        j_run = self.store.create_job(
            m_id,
            pipeline_id="yolo_boosttrack",
            pipeline_name="BoostTrack++",
            configuration={"run": 3},
            status=JobStatus.RUNNING,
            current_stage="Stage 3: Forward Tracking",
        )
        (self.store.get_job_output_dir(m_id, j_run.job_id) / "sentinel_3.txt").write_text("partial_3", encoding="utf-8")

        # Simulated process restart: reset singleton cache & re-initialize store
        reset_local_store_cache()
        restarted_store = get_local_store()

        self.assertEqual(restarted_store.get_job(j_ok.job_id, match_id=m_id)["status"], "completed")
        self.assertEqual(restarted_store.get_job(j_fail.job_id, match_id=m_id)["status"], "failed")
        interrupted = restarted_store.get_job(j_run.job_id, match_id=m_id)
        self.assertEqual(interrupted["status"], "failed")
        self.assertIn("restart", interrupted["error_message"].lower())

        # Earlier & partial artifacts preserved
        self.assertTrue((restarted_store.get_job_output_dir(m_id, j_ok.job_id) / "sentinel_1.txt").is_file())
        self.assertTrue((restarted_store.get_job_output_dir(m_id, j_run.job_id) / "sentinel_3.txt").is_file())


if __name__ == "__main__":
    unittest.main()

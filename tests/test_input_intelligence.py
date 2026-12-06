"""
Comprehensive 12-Case Test Suite for Prompt 04 Match Input Intelligence,
Reference Inspection, Video Sampling, Readiness Assessment, Staleness,
Restart Recovery, and FastAPI Integration.

Uses exclusively small synthetic fixtures in temporary directories.
"""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.preprocessing import (
    InputAnalysisRunner,
    MatchInputAnalyzer,
    ReadinessState,
    SamplingConfig,
)
from src.storage import (
    JobStatus,
    LocalStorageService,
    reset_local_store_cache,
)


def _make_jpeg_bytes(width: int = 160, height: int = 160, color=(40, 120, 220)) -> bytes:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = color
    cv2.rectangle(img, (20, 20), (width - 20, height - 20), (240, 240, 240), 2)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _make_png_bytes(width: int = 160, height: int = 160, color=(180, 60, 40)) -> bytes:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = color
    cv2.circle(img, (width // 2, height // 2), 30, (255, 255, 255), 2)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _make_synthetic_video_bytes(path: Path, frames: int = 12, width: int = 320, height: int = 240, fps: float = 10.0) -> bytes:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), "cv2.VideoWriter failed to open mp4v fixture"
    try:
        for i in range(frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :] = (20 + i * 10, 80, 40)
            cv2.rectangle(frame, (30 + i * 12, 60), (90 + i * 12, 160), (220, 220, 220), -1)
            cv2.putText(frame, f"F{i}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            writer.write(frame)
    finally:
        writer.release()
    return path.read_bytes()


class TestInputIntelligenceMatrix(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.store_root = self.base / "store"
        self.store = LocalStorageService(self.store_root)
        self.video_bytes = _make_synthetic_video_bytes(self.base / "fixture.mp4")

    def tearDown(self):
        reset_local_store_cache()
        self._tmp.cleanup()

    def _create_match_with_video(
        self,
        *,
        name: str = "Test Match",
        team_a: str = "Team Alpha",
        team_b: str = "Team Beta",
        competition_format: str = "League",
        condition: str = "Standard Jerseys",
        attach_valid_video: bool = True,
        corrupt_video: bool = False,
        notes: str | None = None,
    ) -> str:
        m = self.store.create_match(
            name=name,
            match_date="2026-12-05",
            venue="Test Pitch",
            team_a=team_a,
            team_b=team_b,
            competition_format=competition_format,
            player_identification_conditions=condition,
            jersey_number_visibility="Visible",
        )
        if attach_valid_video:
            raw = (
                b"ftypisom\x00\x00\x02\x00isomiso2mp41\x00\x00\x00\x08free\x00\x00\x00\x08mdat"
                if corrupt_video
                else self.video_bytes
            )
            self.store.save_uploaded_video_stream(
                m.match_id,
                stream=io.BytesIO(raw),
                original_filename="match_clip.mp4",
                mime_type="video/mp4",
            )
        if notes:
            self.store.save_operator_knowledge(m.match_id, operator_notes=notes)
        return m.match_id

    # Case 1 — Complete Jersey References
    def test_case_01_complete_jersey_references(self):
        m_id = self._create_match_with_video(condition="Standard Jerseys")
        self.store.save_reference_image(
            m_id,
            content=_make_jpeg_bytes(color=(10, 10, 200)),
            original_filename="alpha_front.jpg",
            category="Jersey front photographs",
            team="Team Alpha",
            mime_type="image/jpeg",
        )
        self.store.save_reference_image(
            m_id,
            content=_make_jpeg_bytes(color=(200, 20, 10)),
            original_filename="beta_back.jpg",
            category="Jersey back photographs",
            team="Team Beta",
            mime_type="image/jpeg",
        )
        self.store.save_reference_image(
            m_id,
            content=_make_png_bytes(),
            original_filename="player_alex.png",
            category="Individual player photographs",
            team="Team Alpha",
            player_name="Alex",
            jersey_number="9",
            mime_type="image/png",
        )

        runner = InputAnalysisRunner(self.store)
        try:
            res = runner.submit_and_wait(m_id, sampling_config=SamplingConfig(max_sampled_frames=4))
            bundle = res["analysis"]
            self.assertEqual(bundle["readiness"]["state"], ReadinessState.READY.value)
            self.assertTrue(bundle["readiness"]["video_ready"])
            self.assertTrue(bundle["readiness"]["reference_ready"])
            self.assertEqual(bundle["reference_analysis"]["total_references"], 3)
            self.assertGreater(bundle["video_analysis"]["sampled_frame_count"], 0)
            self.assertTrue((self.store_root / "matches" / m_id / "preprocessing" / "runs" / bundle["analysis_id"] / "contact_sheet.jpg").is_file())
        finally:
            runner.shutdown()

    # Case 2 — Partial Jersey References
    def test_case_02_partial_jersey_references(self):
        m_id = self._create_match_with_video(condition="Standard Jerseys")
        self.store.save_reference_image(
            m_id,
            content=_make_jpeg_bytes(),
            original_filename="alpha_only.jpg",
            category="Jersey front photographs",
            team="Team Alpha",
            mime_type="image/jpeg",
        )
        bundle = MatchInputAnalyzer(self.store).analyze_match_inputs(m_id, analysis_id="ana_case02")
        self.assertEqual(bundle["readiness"]["state"], ReadinessState.PARTIALLY_READY.value)
        self.assertTrue(bundle["readiness"]["video_ready"])
        self.assertEqual(bundle["readiness"]["blocking_issues"], [])

    # Case 3 — Training Bibs
    def test_case_03_training_bibs(self):
        m_id = self._create_match_with_video(
            competition_format="Training",
            condition="Training Bibs",
        )
        self.store.save_reference_image(
            m_id,
            content=_make_jpeg_bytes(color=(0, 220, 220)),
            original_filename="bib_alpha.jpg",
            category="Training bib references",
            team="Team Alpha",
            mime_type="image/jpeg",
        )
        self.store.save_reference_image(
            m_id,
            content=_make_jpeg_bytes(color=(220, 120, 0)),
            original_filename="bib_beta.jpg",
            category="Training bib references",
            team="Team Beta",
            mime_type="image/jpeg",
        )
        bundle = MatchInputAnalyzer(self.store).analyze_match_inputs(m_id, analysis_id="ana_case03")
        self.assertEqual(bundle["readiness"]["state"], ReadinessState.READY.value)
        self.assertEqual(bundle["reference_analysis"]["counts_by_group"]["bibs"], 2)
        self.assertEqual(bundle["context_analysis"]["competition_format"], "Training")
        self.assertEqual(bundle["context_analysis"]["identification_conditions"], "Training Bibs")

    # Case 4 — Casual / No Standard Kit
    def test_case_04_casual_no_standard_kit(self):
        m_id = self._create_match_with_video(
            competition_format="Casual",
            condition="No Standard Kit",
        )
        bundle = MatchInputAnalyzer(self.store).analyze_match_inputs(m_id, analysis_id="ana_case04")
        self.assertEqual(bundle["readiness"]["state"], ReadinessState.READY.value)
        self.assertTrue(bundle["readiness"]["video_ready"])
        self.assertEqual(bundle["context_analysis"]["identification_conditions"], "No Standard Kit")

    # Case 5 — Mixed Equipment
    def test_case_05_mixed_equipment(self):
        m_id = self._create_match_with_video(
            competition_format="Friendly",
            condition="Mixed Equipment",
        )
        self.store.save_reference_image(
            m_id,
            content=_make_jpeg_bytes(color=(255, 255, 255)),
            original_filename="alpha_jersey.jpg",
            category="Jersey front photographs",
            team="Team Alpha",
            mime_type="image/jpeg",
        )
        self.store.save_reference_image(
            m_id,
            content=_make_jpeg_bytes(color=(0, 200, 0)),
            original_filename="beta_bib.jpg",
            category="Training bib references",
            team="Team Beta",
            mime_type="image/jpeg",
        )
        bundle = MatchInputAnalyzer(self.store).analyze_match_inputs(m_id, analysis_id="ana_case05")
        self.assertEqual(bundle["readiness"]["state"], ReadinessState.READY.value)
        self.assertEqual(bundle["reference_analysis"]["counts_by_group"]["kits"], 1)
        self.assertEqual(bundle["reference_analysis"]["counts_by_group"]["bibs"], 1)

    # Case 6 — Video Only
    def test_case_06_video_only(self):
        m_id = self._create_match_with_video(
            competition_format="League",
            condition="Standard Jerseys",
        )
        bundle = MatchInputAnalyzer(self.store).analyze_match_inputs(m_id, analysis_id="ana_case06")
        self.assertEqual(bundle["readiness"]["state"], ReadinessState.INSUFFICIENT_INFORMATION.value)
        self.assertTrue(bundle["readiness"]["video_ready"])
        self.assertEqual(bundle["readiness"]["blocking_issues"], [])

    # Case 7 — Invalid / Corrupt Video
    def test_case_07_invalid_video_blocked(self):
        m_id = self._create_match_with_video(attach_valid_video=True, corrupt_video=True)
        bundle = MatchInputAnalyzer(self.store).analyze_match_inputs(m_id, analysis_id="ana_case07")
        self.assertEqual(bundle["readiness"]["state"], ReadinessState.BLOCKED.value)
        self.assertFalse(bundle["readiness"]["video_ready"])
        self.assertGreater(len(bundle["readiness"]["blocking_issues"]), 0)

    # Case 8 — Invalid, Corrupt, Wrong-Extension, and Missing Images
    def test_case_08_invalid_and_missing_images(self):
        m_id = self._create_match_with_video(condition="Standard Jerseys")
        # 1) Wrong extension: PNG bytes saved with .jpg name
        ref_ext = self.store.save_reference_image(
            m_id,
            content=_make_png_bytes(),
            original_filename="png_named_as.jpg",
            category="Jersey front photographs",
            team="Team Alpha",
            mime_type="image/png",
        )
        # 2) Valid image later corrupted on disk
        ref_corrupt = self.store.save_reference_image(
            m_id,
            content=_make_jpeg_bytes(),
            original_filename="corrupted_later.jpg",
            category="Jersey front photographs",
            team="Team Beta",
            mime_type="image/jpeg",
        )
        # 3) Missing file on disk
        ref_missing = self.store.save_reference_image(
            m_id,
            content=_make_jpeg_bytes(),
            original_filename="deleted_manually.jpg",
            category="Other match references",
            mime_type="image/jpeg",
        )

        # Simulate disk corruption & missing file outside API
        (self.store_root / ref_corrupt.relative_path).write_bytes(b"corrupt_bytes_not_jpeg")
        (self.store_root / ref_missing.relative_path).unlink()

        bundle = MatchInputAnalyzer(self.store).analyze_match_inputs(m_id, analysis_id="ana_case08")
        self.assertEqual(bundle["readiness"]["state"], ReadinessState.NEEDS_OPERATOR_REVIEW.value)
        self.assertEqual(bundle["reference_analysis"]["invalid_or_missing_references"], 2)
        by_id = {i["asset_id"]: i for i in bundle["reference_analysis"]["items"]}
        self.assertEqual(by_id[ref_ext.asset_id]["integrity_status"], "extension_mismatch")
        self.assertEqual(by_id[ref_corrupt.asset_id]["integrity_status"], "corrupt")
        self.assertEqual(by_id[ref_missing.asset_id]["integrity_status"], "missing")

    # Case 9 — Duplicate References
    def test_case_09_duplicate_references(self):
        m_id = self._create_match_with_video(condition="No Standard Kit")
        dup_bytes = _make_jpeg_bytes(color=(90, 90, 90))
        r1 = self.store.save_reference_image(
            m_id,
            content=dup_bytes,
            original_filename="copy_one.jpg",
            category="Other match references",
            team="Team Alpha",
            mime_type="image/jpeg",
        )
        r2 = self.store.save_reference_image(
            m_id,
            content=dup_bytes,
            original_filename="copy_two.jpg",
            category="Other match references",
            team="Team Alpha",
            mime_type="image/jpeg",
        )
        bundle = MatchInputAnalyzer(self.store).analyze_match_inputs(m_id, analysis_id="ana_case09")
        self.assertEqual(len(bundle["reference_analysis"]["duplicate_groups"]), 1)
        self.assertTrue((self.store_root / r1.relative_path).is_file())
        self.assertTrue((self.store_root / r2.relative_path).is_file())

    # Case 10 — Stale Analysis & Non-Overwriting History
    def test_case_10_stale_analysis_preserved(self):
        m_id = self._create_match_with_video(condition="Standard Jerseys")
        runner = InputAnalysisRunner(self.store)
        try:
            r1 = runner.submit_and_wait(m_id)["analysis"]
            a1 = r1["analysis_id"]
            self.assertFalse(r1["is_stale"])

            # Modify operator knowledge & add reference -> previous analysis becomes stale
            self.store.save_operator_knowledge(m_id, operator_notes="Updated kit info")
            stale_prev = self.store.get_preprocessing_run(m_id, a1)
            self.assertTrue(stale_prev["is_stale"])
            self.assertGreater(len(stale_prev["stale_reasons"]), 0)

            # Second analysis runs cleanly without deleting first run
            r2 = runner.submit_and_wait(m_id)["analysis"]
            a2 = r2["analysis_id"]
            self.assertNotEqual(a1, a2)
            self.assertFalse(r2["is_stale"])

            runs = self.store.list_preprocessing_runs(m_id)
            self.assertEqual(len(runs), 2)
        finally:
            runner.shutdown()

    # Case 11 — Interrupted Job Restart & Recovery
    def test_case_11_restart_recovery_interrupted_job(self):
        m_id = self._create_match_with_video(condition="No Standard Kit")
        # Simulate an active input_analysis job left in 'running' state during crash
        interrupted_job = self.store.create_job(
            m_id,
            pipeline_id="input_analysis",
            pipeline_name="Match Input Intelligence & Pre-Processing",
            job_type="input_analysis",
            configuration={"analysis_id": "ana_interrupted"},
            status=JobStatus.RUNNING,
            current_stage="Video Inspection Started",
            progress_pct=None,
        )
        self.store.allocate_preprocessing_run_dir(m_id, "ana_interrupted")

        # Restart LocalStorageService cleanly against same root
        restarted = LocalStorageService(self.store_root)
        recovered_job = restarted.get_job(interrupted_job.job_id, match_id=m_id)
        self.assertEqual(recovered_job["status"], JobStatus.FAILED.value)
        self.assertIn("Interrupted", recovered_job["current_stage"])
        self.assertIsNotNone(recovered_job["error_message"])
        events = restarted.get_job_events(m_id, interrupted_job.job_id)
        self.assertTrue(any(e["event_type"] == "job_interrupted" for e in events))

    # Case 12 — API & Frontend Integration Compatibility
    def test_case_12_api_endpoints_integration(self):
        prev_root = os.environ.get("SPORTSALGO_DATA_ROOT")
        os.environ["SPORTSALGO_DATA_ROOT"] = str(self.store_root)
        reset_local_store_cache()
        try:
            from src.server import app

            client = TestClient(app)
            m_res = client.post(
                "/api/matches",
                json={
                    "name": "API Input Check FC",
                    "match_date": "2026-12-05",
                    "team_a": "Home",
                    "team_b": "Away",
                    "competition_format": "Friendly",
                    "player_identification_conditions": "No Standard Kit",
                    "jersey_number_visibility": "Not Visible",
                },
            )
            self.assertEqual(m_res.status_code, 200)
            m_id = m_res.json()["match_id"]

            v_res = client.post(
                f"/api/matches/{m_id}/video",
                files={"video": ("clip.mp4", io.BytesIO(self.video_bytes), "video/mp4")},
            )
            self.assertEqual(v_res.status_code, 200)

            trigger_res = client.post(
                f"/api/matches/{m_id}/input-analysis",
                json={"max_sampled_frames": 4, "sync": True},
            )
            self.assertEqual(trigger_res.status_code, 200)
            t_json = trigger_res.json()
            self.assertTrue(t_json["ok"])
            a_id = t_json["analysis_id"]
            self.assertEqual(t_json["analysis"]["readiness"]["state"], "READY")

            overview = client.get(f"/api/matches/{m_id}/input-analysis")
            self.assertEqual(overview.status_code, 200)
            ov_json = overview.json()
            self.assertEqual(ov_json["latest"]["analysis_id"], a_id)
            self.assertEqual(len(ov_json["runs"]), 1)
            self.assertGreaterEqual(len(ov_json["jobs"][0]["events"]), 8)

            sheet_url = f"/api/matches/{m_id}/input-analysis/{a_id}/asset/contact_sheet.jpg"
            sheet_res = client.get(sheet_url)
            self.assertEqual(sheet_res.status_code, 200)
            self.assertGreater(len(sheet_res.content), 100)

            # Security check: cannot traverse out of run dir
            bad_asset = client.get(
                f"/api/matches/{m_id}/input-analysis/{a_id}/asset/../../match.json"
            )
            self.assertIn(bad_asset.status_code, (400, 403, 404))
        finally:
            reset_local_store_cache()
            if prev_root is None:
                os.environ.pop("SPORTSALGO_DATA_ROOT", None)
            else:
                os.environ["SPORTSALGO_DATA_ROOT"] = prev_root


if __name__ == "__main__":
    unittest.main()

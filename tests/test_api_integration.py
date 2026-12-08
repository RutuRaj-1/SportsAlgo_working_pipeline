"""
SportsAlgo Modern API Integration & Local Storage Test Suite.
Validates complete lifecycle across FastAPI + LocalStorageService inside an
isolated temporary SPORTSALGO_DATA_ROOT (never touching data/sportsalgo_local or data/work).
"""
import io
import os
import tempfile
import unittest
from fastapi.testclient import TestClient

from src.storage import reset_local_store_cache


class TestApiIntegration(unittest.TestCase):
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

    def test_complete_match_lifecycle(self):
        client = self.client

        # 1. Health & capabilities check
        h = client.get("/api/health")
        self.assertEqual(h.status_code, 200)
        h_json = h.json()
        self.assertEqual(h_json["status"], "healthy")
        self.assertEqual(h_json["storage_backend"], "local_filesystem")
        self.assertTrue(h_json["storage"]["storage_ready"])

        caps = client.get("/api/system/capabilities")
        self.assertEqual(caps.status_code, 200)
        self.assertTrue(caps.json()["storage"]["storage_ready"])

        # 2. Match Creation
        match_payload = {
            "name": "Audit FC vs Lineage United",
            "match_date": "2026-11-26",
            "venue": "Olympic Grand Arena",
            "team_a": "Audit FC",
            "team_b": "Lineage United",
            "competition_format": "League",
            "player_identification_conditions": "Standard Jerseys",
            "jersey_number_visibility": "Visible",
            "roster_available": True,
            "has_reference_images": False,
        }
        res = client.post("/api/matches", json=match_payload)
        self.assertEqual(res.status_code, 200)
        match_id = res.json()["match_id"]
        self.assertTrue(match_id.startswith("match_"))

        # 3. Match Retrieval & Operator Knowledge Retrieval
        m_get = client.get(f"/api/matches/{match_id}")
        self.assertEqual(m_get.status_code, 200)
        m_data = m_get.json()
        self.assertEqual(m_data["name"], "Audit FC vs Lineage United")
        self.assertEqual(m_data["competition_format"], "League")
        self.assertEqual(m_data["player_identification_conditions"], "Standard Jerseys")
        self.assertEqual(m_data["reference_images_count"], 0)

        k_res = client.put(
            f"/api/matches/{match_id}/knowledge",
            json={"operator_notes": "Night lights; Audit FC in white shirts."},
        )
        self.assertEqual(k_res.status_code, 200)
        self.assertIn("Night lights", k_res.json()["operator_notes"])

        # 4. Reference Image Upload (valid JPEG bytes)
        jpeg_bytes = (
            b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00`\x00`\x00\x00"
            b"\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t\x08"
            b"\n\x0c\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a\x1f\x1e"
            b"\x1d\x1a\x1c\x1c $.' \",#\x1c\x1c(7),01444\x1f'9=82<.342"
            b"\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00"
            b"\xff\xc4\x00\x1f\x00\x00\x01\x05\x01\x01\x01\x01\x01\x01\x00\x00"
            b"\x00\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n\x0b"
            b"\xff\xda\x00\x08\x01\x01\x00\x00?\x00\xbf\x00\xff\xd9"
        )
        upload_data = {
            "team": "Audit FC",
            "category": "Jersey front photographs",
            "player_name": "Marcus Test",
            "jersey_number": "10",
            "description": "Home kit reference photo",
            "tags": "home,primary,striker",
        }
        files = {"file": ("test_player_10.jpg", io.BytesIO(jpeg_bytes), "image/jpeg")}
        r_upload = client.post(
            f"/api/matches/{match_id}/reference-images", data=upload_data, files=files
        )
        self.assertEqual(r_upload.status_code, 200)
        img_id = r_upload.json()["image_id"]
        self.assertTrue(img_id.startswith("img_"))

        # Reject disguised executable claiming .jpg
        bad_upload = client.post(
            f"/api/matches/{match_id}/reference-images",
            data={"category": "Other match references"},
            files={"file": ("malware.jpg", io.BytesIO(b"MZ_NOT_AN_IMAGE"), "image/jpeg")},
        )
        self.assertEqual(bad_upload.status_code, 400)

        # 5. Image Stream Retrieval & Counter Check
        img_stream = client.get(f"/api/reference-images/{img_id}/file")
        self.assertEqual(img_stream.status_code, 200)
        self.assertEqual(len(img_stream.content), len(jpeg_bytes))

        m_chk = client.get(f"/api/matches/{match_id}").json()
        self.assertEqual(m_chk["has_reference_images"], 1)
        self.assertEqual(m_chk["reference_images_count"], 1)

        # 6. Video Upload & Video Metadata Endpoint
        fake_mp4_bytes = b"ftypisom\x00\x00\x02\x00isomiso2mp41\x00\x00\x00\x08free\x00\x00\x00\x08mdat"
        v_files = {"video": ("match_recording.mp4", io.BytesIO(fake_mp4_bytes), "video/mp4")}
        v_res = client.post(f"/api/matches/{match_id}/video", files=v_files)
        self.assertEqual(v_res.status_code, 200)
        v_data = v_res.json()
        self.assertEqual(v_data["video_filename"], "match_recording.mp4")

        v_meta = client.get(f"/api/matches/{match_id}/video-metadata")
        self.assertEqual(v_meta.status_code, 200)
        self.assertEqual(v_meta.json()["original_filename"], "match_recording.mp4")

        m_chk2 = client.get(f"/api/matches/{match_id}").json()
        self.assertEqual(m_chk2["video_uploaded"], 1)
        self.assertEqual(m_chk2["status"], "ready")

        # 7. Processing Job Gate Checks (Prompt 04/05 Readiness Enforcement)
        job_payload = {
            "pipeline_id": "deep_eiou_swin6",
            "parameters": {"conf_threshold": 0.40, "nms_iou": 0.50},
        }
        # Cannot queue CV execution before Input Analysis runs
        pre_res = client.post(f"/api/matches/{match_id}/process", json=job_payload)
        self.assertEqual(pre_res.status_code, 400)

        # Running Input Analysis on invalid fake MP4 bytes yields BLOCKED state
        ana_res = client.post(f"/api/matches/{match_id}/input-analysis", json={"sync": True})
        self.assertEqual(ana_res.status_code, 200)
        self.assertEqual(ana_res.json()["analysis"]["readiness"]["state"], "BLOCKED")

        # BLOCKED match must still be rejected by POST /process
        j_res = client.post(f"/api/matches/{match_id}/process", json=job_payload)
        self.assertEqual(j_res.status_code, 400)

        # Input Analysis creates 1 pre-processing job record
        jobs_list = client.get(f"/api/matches/{match_id}/jobs").json()
        self.assertEqual(len(jobs_list), 1)
        self.assertEqual(jobs_list[0]["pipeline_id"], "input_analysis")
        self.assertEqual(jobs_list[0]["status"], "completed")

        job_id = jobs_list[0]["job_id"]
        events = client.get(f"/api/matches/{match_id}/jobs/{job_id}/events")
        self.assertEqual(events.status_code, 200)
        self.assertGreaterEqual(len(events.json()), 1)

        # Analysis still honestly unavailable (404) since no CV job has executed
        an_res = client.get(f"/api/matches/{match_id}/analysis")
        self.assertEqual(an_res.status_code, 404)

        # 8. Human Review Submission
        rev_payload = {
            "track_id": 101,
            "action": "confirm",
            "candidate_id": "P_101",
            "assigned_player_name": "Marcus Test",
            "confidence": 0.96,
            "notes": "Verified against Jersey Front reference photo",
            "reviewer": "Senior Analyst",
        }
        rev_res = client.post(f"/api/matches/{match_id}/reviews", json=rev_payload)
        self.assertEqual(rev_res.status_code, 200)

        v_refs = client.get(f"/api/matches/{match_id}/verified-references").json()
        self.assertEqual(len(v_refs), 1)
        self.assertEqual(v_refs[0]["assigned_player_name"], "Marcus Test")

        # 9. Path traversal protection on /media
        trav = client.get("/api/media/../../.env")
        self.assertIn(trav.status_code, (400, 403, 404))

        # 10. Reference delete & match archival to .trash
        del_img = client.delete(f"/api/reference-images/{img_id}")
        self.assertEqual(del_img.status_code, 200)
        self.assertIsNotNone(del_img.json()["archived_to"])

        del_match = client.delete(f"/api/matches/{match_id}")
        self.assertEqual(del_match.status_code, 200)
        self.assertIsNotNone(del_match.json()["archived_to"])

        # Verify 404 after archival
        self.assertEqual(client.get(f"/api/matches/{match_id}").status_code, 404)


if __name__ == "__main__":
    unittest.main()

"""
SportsAlgo Modern API Integration & Data Lineage Test Suite.
Validates complete lifecycle from match creation, reference photo upload,
video upload, job dispatch, human identity review recording, through cleanup.
"""
import io
import os
import unittest
from pathlib import Path
from fastapi.testclient import TestClient
from src.server import app

client = TestClient(app)


class TestApiIntegration(unittest.TestCase):
    def test_complete_match_lifecycle(self):
        # 1. Health check
        h = client.get("/api/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.json()["status"], "healthy")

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

        # 3. Match Retrieval
        m_get = client.get(f"/api/matches/{match_id}")
        self.assertEqual(m_get.status_code, 200)
        m_data = m_get.json()
        self.assertEqual(m_data["name"], "Audit FC vs Lineage United")
        self.assertEqual(m_data["competition_format"], "League")
        self.assertEqual(m_data["player_identification_conditions"], "Standard Jerseys")
        self.assertEqual(m_data["reference_images_count"], 0)

        # 4. Reference Image Upload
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
        r_upload = client.post(f"/api/matches/{match_id}/reference-images", data=upload_data, files=files)
        self.assertEqual(r_upload.status_code, 200)
        img_id = r_upload.json()["image_id"]
        self.assertTrue(img_id.startswith("img_"))

        # 5. Image Stream Retrieval
        img_stream = client.get(f"/api/reference-images/{img_id}/file")
        self.assertEqual(img_stream.status_code, 200)
        self.assertEqual(len(img_stream.content), len(jpeg_bytes))

        # Check match reference image counter incremented
        m_chk = client.get(f"/api/matches/{match_id}").json()
        self.assertEqual(m_chk["has_reference_images"], 1)
        self.assertEqual(m_chk["reference_images_count"], 1)

        # 6. Video Upload
        fake_mp4_bytes = b"ftypisom\x00\x00\x02\x00isomiso2mp41\x00\x00\x00\x08free\x00\x00\x00\x08mdat"
        v_files = {"video": ("match_recording.mp4", io.BytesIO(fake_mp4_bytes), "video/mp4")}
        v_res = client.post(f"/api/matches/{match_id}/video", files=v_files)
        self.assertEqual(v_res.status_code, 200)
        v_data = v_res.json()
        self.assertEqual(v_data["video_filename"], "match_recording.mp4")

        m_chk2 = client.get(f"/api/matches/{match_id}").json()
        self.assertEqual(m_chk2["video_uploaded"], 1)
        self.assertEqual(m_chk2["status"], "ready")

        # 7. Processing Job Dispatch
        job_payload = {
            "pipeline_id": "deep_eiou_swin6",
            "parameters": {"conf_threshold": 0.40, "nms_iou": 0.50},
        }
        j_res = client.post(f"/api/matches/{match_id}/process", json=job_payload)
        self.assertEqual(j_res.status_code, 200)
        job_id = j_res.json()["job_id"]

        jobs_list = client.get(f"/api/matches/{match_id}/jobs").json()
        self.assertEqual(len(jobs_list), 1)
        self.assertEqual(jobs_list[0]["job_id"], job_id)
        self.assertEqual(jobs_list[0]["status"], "queued")
        self.assertIn("Queued", jobs_list[0]["current_stage"])

        # 8. Human Review Submission
        rev_payload = {
            "track_id": 101,
            "action": "confirm",
            "assigned_player_id": "P_101",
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

        # 9. Clean up test match & assets
        del_img = client.delete(f"/api/reference-images/{img_id}")
        self.assertEqual(del_img.status_code, 200)

        del_match = client.delete(f"/api/matches/{match_id}")
        self.assertEqual(del_match.status_code, 200)

        # Verify 404 after deletion
        self.assertEqual(client.get(f"/api/matches/{match_id}").status_code, 404)


if __name__ == "__main__":
    unittest.main()

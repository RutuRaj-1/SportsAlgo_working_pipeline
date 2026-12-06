"""
Comprehensive Unit & Integration Tests for SportsAlgo Local Filesystem Storage
and Non-Destructive SQLite Migration.

All tests execute strictly inside temporary directories and never read from or
mutate real project workspace files, model weights, or databases.
"""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.migrate_sqlite_to_local_store import (
    MigrationCollisionError,
    inspect_sqlite_source,
    run_migration,
)
from src.storage import (
    JobStatus,
    LocalStorageService,
    StorageConflictError,
    StorageNotFoundError,
    StorageSecurityError,
    StorageValidationError,
    reset_local_store_cache,
)

VALID_JPEG = (
    b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00`\x00`\x00\x00"
    b"\xff\xd9"
)
VALID_PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
VALID_MP4 = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2mdat\x00\x00\x00\x08free"


class TestLocalStorageArchitecture(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "sportsalgo_local"
        self.store = LocalStorageService(self.root)

    def tearDown(self):
        reset_local_store_cache()
        self._tmp.cleanup()

    def test_store_manifest_and_directory_structure(self):
        self.assertTrue((self.root / "store_manifest.json").is_file())
        self.assertTrue((self.root / "matches").is_dir())
        self.assertTrue((self.root / ".trash").is_dir())
        self.assertTrue((self.root / "migration_reports").is_dir())

        health = self.store.get_health_info()
        self.assertTrue(health["storage_ready"])
        self.assertEqual(health["storage_backend"], "local_filesystem")

    def test_match_crud_and_restart_recovery(self):
        created = self.store.create_match(
            name="Derby Cup Final",
            match_date="2026-12-01",
            venue="North Field",
            team_a="Reds",
            team_b="Blues",
            competition_format="Tournament",
            player_identification_conditions="Training Bibs",
            jersey_number_visibility="Partially Visible",
            roster_available=False,
        )
        m_id = created.match_id
        self.store.update_match(m_id, venue="Updated Main Pitch")

        # Simulate backend restart with a brand new service instance pointing at same root
        restarted_store = LocalStorageService(self.root)
        loaded = restarted_store.get_match(m_id)
        self.assertEqual(loaded.name, "Derby Cup Final")
        self.assertEqual(loaded.venue, "Updated Main Pitch")
        self.assertEqual(loaded.player_identification_conditions, "Training Bibs")

        listed = restarted_store.list_matches(identification_conditions="Training Bibs")
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["match_id"], m_id)

        # Archival moves to .trash cleanly rather than deleting permanently
        trash_rel = restarted_store.archive_match(m_id)
        self.assertTrue((self.root / trash_rel).is_dir())
        with self.assertRaises(StorageNotFoundError):
            restarted_store.get_match(m_id)

    def test_reference_uploads_validation_and_soft_delete(self):
        m = self.store.create_match(
            name="Ref Test",
            match_date=None,
            venue=None,
            team_a="Alpha",
            team_b="Beta",
            competition_format="Casual",
            player_identification_conditions="Standard Jerseys",
        )
        ref1 = self.store.save_reference_image(
            m.match_id,
            content=VALID_JPEG,
            original_filename="my player front (1).jpg",
            category="Jersey front photographs",
            team="Alpha",
            player_name="Player One",
            jersey_number="7",
            mime_type="image/jpeg",
        )
        ref2 = self.store.save_reference_image(
            m.match_id,
            content=VALID_PNG,
            original_filename="team_group.png",
            category="Team group photographs",
            team="Alpha",
            mime_type="image/png",
        )
        self.assertEqual(ref1.original_filename, "my_player_front_1_.jpg")
        self.assertEqual(ref1.sha256, hashlib.sha256(VALID_JPEG).hexdigest())
        self.assertTrue((self.root / ref1.relative_path).is_file())
        self.assertIn("references/kits/", ref1.relative_path)
        self.assertIn("references/team_a/", ref2.relative_path)

        # Reject invalid content masquerading as JPG
        with self.assertRaises(StorageValidationError):
            self.store.save_reference_image(
                m.match_id,
                content=b"#!/bin/sh\necho bad",
                original_filename="script.jpg",
                category="Other match references",
                mime_type="image/jpeg",
            )

        # Deleting moves underlying asset to .trash instead of destroying file
        res = self.store.delete_reference_image(ref1.asset_id, match_id=m.match_id)
        self.assertTrue((self.root / res["archived_to"]).is_file())
        remaining = self.store.list_reference_images(m.match_id)
        self.assertEqual(len(remaining), 1)
        self.assertEqual(remaining[0]["asset_id"], ref2.asset_id)

    def test_video_persistence_non_overwrite_and_validation(self):
        m = self.store.create_match(
            name="Video Guard Match",
            match_date="2026-12-01",
            venue=None,
            team_a="Home",
            team_b="Away",
            competition_format="Friendly",
            player_identification_conditions="Unknown",
        )

        # Reject invalid video payload
        with self.assertRaises(StorageValidationError):
            self.store.save_uploaded_video_stream(
                m.match_id,
                stream=io.BytesIO(b"MZ_EXECUTABLE_HEADER"),
                original_filename="clip.mp4",
                mime_type="video/mp4",
            )

        v1 = self.store.save_uploaded_video_stream(
            m.match_id,
            stream=io.BytesIO(VALID_MP4),
            original_filename="match_half_1.mp4",
            mime_type="video/mp4",
        )
        v1_path = self.root / v1.relative_path
        self.assertTrue(v1_path.is_file())
        self.assertEqual(v1.sha256, hashlib.sha256(VALID_MP4).hexdigest())

        # Second upload must NOT overwrite first file on disk
        second_bytes = VALID_MP4 + b"\x00\x00\x00\x08skip"
        v2 = self.store.save_uploaded_video_stream(
            m.match_id,
            stream=io.BytesIO(second_bytes),
            original_filename="match_half_1.mp4",
            mime_type="video/mp4",
        )
        self.assertNotEqual(v1.relative_path, v2.relative_path)
        self.assertEqual(v1_path.read_bytes(), VALID_MP4)
        self.assertEqual((self.root / v2.relative_path).read_bytes(), second_bytes)
        self.assertEqual(len(v2.previous_uploads), 1)

    def test_job_config_snapshot_events_and_restart_recovery(self):
        m = self.store.create_match(
            name="Job Match",
            match_date="2026-12-01",
            venue=None,
            team_a="A",
            team_b="B",
            competition_format="League",
            player_identification_conditions="Standard Jerseys",
        )
        cfg = {"conf_threshold": 0.42, "aflink_gap": 45}
        job = self.store.create_job(
            m.match_id,
            pipeline_id="deep_eiou_swin6",
            pipeline_name="SportsAlgo Deep-EIoU",
            configuration=cfg,
        )
        # Mutating caller dict does not alter persisted snapshot
        cfg["conf_threshold"] = 0.99

        self.store.append_job_event(
            m.match_id,
            job.job_id,
            event_type="operator_note",
            status=JobStatus.QUEUED,
            message="Verified queue configuration.",
        )

        restarted = LocalStorageService(self.root)
        fetched = restarted.get_job(job.job_id, match_id=m.match_id)
        self.assertEqual(fetched["status"], "queued")
        self.assertEqual(fetched["configuration_snapshot"]["conf_threshold"], 0.42)
        events = restarted.get_job_events(m.match_id, job.job_id)
        self.assertEqual(len(events), 2)

    def test_human_reviews_persistence_and_replacement(self):
        m = self.store.create_match(
            name="Review Match",
            match_date="2026-12-01",
            venue=None,
            team_a="A",
            team_b="B",
            competition_format="League",
            player_identification_conditions="Standard Jerseys",
        )
        r1 = self.store.save_review(
            m.match_id,
            track_id=12,
            action="unresolved",
            reviewer="Analyst 1",
            notes="Occluded",
        )
        r2 = self.store.save_review(
            m.match_id,
            track_id=12,
            action="manual_assign",
            candidate_id="P12",
            assigned_player_name="Alex #9",
            reviewer="Lead Analyst",
        )
        reviews = self.store.list_reviews(m.match_id)
        self.assertEqual(len(reviews), 1)
        self.assertEqual(reviews[0]["review_id"], r2.review_id)
        self.assertEqual(reviews[0]["reviewer"], "Lead Analyst")
        # Superseded review preserved in .trash
        archived_old = list((self.root / ".trash").glob(f"*{r1.review_id}*"))
        self.assertEqual(len(archived_old), 1)

    def test_path_safety_corrupt_json_and_concurrent_updates(self):
        with self.assertRaises(StorageSecurityError):
            self.store.safe_resolve("../../secret.txt")
        with self.assertRaises(StorageSecurityError):
            self.store.safe_resolve(str(Path("/abs/path.json")))
        with self.assertRaises(StorageValidationError):
            self.store.validate_identifier("../bad_id", "match_id")

        m = self.store.create_match(
            name="Concurrency Match",
            match_date="2026-12-01",
            venue=None,
            team_a="Team 1",
            team_b="Team 2",
            competition_format="League",
            player_identification_conditions="Standard Jerseys",
        )

        def worker(i: int):
            self.store.save_reference_image(
                m.match_id,
                content=VALID_JPEG,
                original_filename=f"ref_{i}.jpg",
                category="Other match references",
                mime_type="image/jpeg",
            )

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(worker, range(12)))

        refs = self.store.list_reference_images(m.match_id)
        self.assertEqual(len(refs), 12)

        # Corrupted JSON detection
        manifest_file = self.root / "matches" / m.match_id / "match.json"
        manifest_file.write_text("{corrupt_json", encoding="utf-8")
        with self.assertRaises(StorageValidationError):
            self.store.get_match(m.match_id)


class TestSqliteMigration(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.db_path = self.base / "legacy_work" / "sportsalgo_app.db"
        self.work_root = self.base / "legacy_work"
        self.store_root = self.base / "local_store"
        self.work_root.mkdir(parents=True, exist_ok=True)

        # Create realistic legacy source media
        self.src_vid = self.work_root / "matches" / "match_mig01" / "clip.mp4"
        self.src_vid.parent.mkdir(parents=True, exist_ok=True)
        self.src_vid.write_bytes(VALID_MP4)

        self.src_img = self.work_root / "reference_images" / "match_mig01" / "img_mig01.jpg"
        self.src_img.parent.mkdir(parents=True, exist_ok=True)
        self.src_img.write_bytes(VALID_JPEG)

        # Orphaned legacy dir
        orphan = self.work_root / "matches" / "match_orphan99" / "orphan.mp4"
        orphan.parent.mkdir(parents=True, exist_ok=True)
        orphan.write_bytes(VALID_MP4)

        conn = sqlite3.connect(str(self.db_path))
        conn.executescript(
            """
            CREATE TABLE matches (
                match_id TEXT PRIMARY KEY, name TEXT, match_date TEXT, venue TEXT,
                team_a TEXT, team_b TEXT, competition_format TEXT,
                player_identification_conditions TEXT, jersey_number_visibility TEXT,
                roster_available INTEGER, has_reference_images INTEGER, video_uploaded INTEGER,
                video_path TEXT, video_filename TEXT, video_duration_s REAL, video_fps REAL,
                video_frames INTEGER, status TEXT, created_at TEXT
            );
            CREATE TABLE reference_images (
                image_id TEXT PRIMARY KEY, match_id TEXT, team TEXT, category TEXT,
                player_name TEXT, jersey_number TEXT, description TEXT, tags TEXT,
                file_path TEXT, file_name TEXT, file_size_bytes INTEGER, mime_type TEXT, created_at TEXT
            );
            CREATE TABLE pipeline_jobs (
                job_id TEXT PRIMARY KEY, match_id TEXT, pipeline_id TEXT, pipeline_name TEXT,
                status TEXT, progress_pct INTEGER, current_stage TEXT, started_at TEXT,
                completed_at TEXT, logs TEXT, error_message TEXT, configuration TEXT
            );
            CREATE TABLE human_reviews (
                review_id TEXT PRIMARY KEY, match_id TEXT, track_id INTEGER, action TEXT,
                assigned_player_id TEXT, assigned_player_name TEXT, confidence REAL,
                reviewer TEXT, notes TEXT, created_at TEXT
            );
            """
        )
        conn.execute(
            "INSERT INTO matches VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "match_mig01",
                "Migrated Match",
                "2026-11-01",
                "Old Arena",
                "Home",
                "Away",
                "League",
                "Standard Jerseys",
                "Visible",
                1,
                1,
                1,
                str(self.src_vid),
                "clip.mp4",
                12.0,
                30.0,
                360,
                "queued",
                "2026-11-01T10:00:00+00:00",
            ),
        )
        conn.execute(
            "INSERT INTO reference_images VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "img_mig01",
                "match_mig01",
                "Home",
                "Jersey front photographs",
                "Pat",
                "4",
                "Migrated jersey photo",
                "home",
                str(self.src_img),
                "pat_4.jpg",
                len(VALID_JPEG),
                "image/jpeg",
                "2026-11-01T10:01:00+00:00",
            ),
        )
        conn.execute(
            "INSERT INTO pipeline_jobs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "job_mig01",
                "match_mig01",
                "deep_eiou_swin6",
                "SportsAlgo Deep-EIoU",
                "queued",
                0,
                "Queued",
                "2026-11-01T10:02:00+00:00",
                None,
                "",
                None,
                json.dumps({"conf_threshold": 0.35}),
            ),
        )
        conn.execute(
            "INSERT INTO human_reviews VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "rev_mig01",
                "match_mig01",
                5,
                "confirm",
                "P4",
                "Pat #4",
                0.95,
                "Auditor",
                "Clear number",
                "2026-11-01T10:05:00+00:00",
            ),
        )
        conn.commit()
        conn.close()

    def tearDown(self):
        reset_local_store_cache()
        self._tmp.cleanup()

    def test_dry_run_migration_idempotency_and_collision_guard(self):
        before_db_sha = hashlib.sha256(self.db_path.read_bytes()).hexdigest()

        # 1. Dry-run checks counts & orphaned dir without creating destination matches
        dry = run_migration(
            db_path=self.db_path,
            legacy_work_root=self.work_root,
            store_root=self.store_root,
            dry_run=True,
            write_report=False,
        )
        self.assertEqual(dry["source_counts"]["matches"], 1)
        self.assertEqual(len(dry["orphaned_directories"]), 1)
        self.assertFalse(self.store_root.exists())

        # 2. Execute migration
        res1 = run_migration(
            db_path=self.db_path,
            legacy_work_root=self.work_root,
            store_root=self.store_root,
            dry_run=False,
        )
        self.assertEqual(res1["migrated"], {"matches": 1, "videos": 1, "references": 1, "jobs": 1, "reviews": 1})
        self.assertTrue((self.store_root / res1["report_file"]).is_file())

        # Verify source SQLite DB untouched byte-for-byte
        after_db_sha = hashlib.sha256(self.db_path.read_bytes()).hexdigest()
        self.assertEqual(before_db_sha, after_db_sha)

        # Verify migrated records in LocalStorageService
        store = LocalStorageService(self.store_root)
        self.assertEqual(store.get_match("match_mig01").name, "Migrated Match")
        self.assertEqual(store.get_video_metadata("match_mig01").sha256, hashlib.sha256(VALID_MP4).hexdigest())
        self.assertEqual(len(store.list_reference_images("match_mig01")), 1)
        self.assertEqual(len(store.list_match_jobs("match_mig01")), 1)
        self.assertEqual(len(store.list_reviews("match_mig01")), 1)

        # 3. Re-running migration must be idempotent (0 new writes, 0 duplicates)
        res2 = run_migration(
            db_path=self.db_path,
            legacy_work_root=self.work_root,
            store_root=self.store_root,
            dry_run=False,
        )
        self.assertEqual(res2["migrated"], {"matches": 0, "videos": 0, "references": 0, "jobs": 0, "reviews": 0})
        self.assertEqual(res2["skipped_existing"], {"matches": 1, "videos": 1, "references": 1, "jobs": 1, "reviews": 1})

        # 4. Destination collision must stop migration without overwriting
        store.update_match("match_mig01", name="Independently Modified Name")
        with self.assertRaises(MigrationCollisionError):
            run_migration(
                db_path=self.db_path,
                legacy_work_root=self.work_root,
                store_root=self.store_root,
                dry_run=False,
            )
        self.assertEqual(store.get_match("match_mig01").name, "Independently Modified Name")


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""
SportsAlgo — Development Demo Seed Script
Explicit developer-only utility to populate mock/sample match records for offline UI testing.
DO NOT RUN IN PRODUCTION. Fresh application startup does not execute this script.
"""

import datetime
import os
import sqlite3
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = Path(os.getenv("WORK_ROOT", str(REPO_ROOT / "data" / "work")))
DB_PATH = WORK_ROOT / "sportsalgo_app.db"


def seed_demo(force: bool = False):
    if not DB_PATH.exists():
        print(f"[ERR] Database not found at {DB_PATH}. Start server or initialize DB first.")
        sys.exit(1)

    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.execute("SELECT COUNT(*) as cnt FROM matches")
    cnt = cur.fetchone()["cnt"]
    if cnt > 0 and not force:
        print(f"[INFO] Matches table already contains {cnt} records. Pass --force to insert anyway.")
        conn.close()
        return

    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    yolo_day = REPO_ROOT / "Video Testing (Yolo Versions)" / "Video_Testing_Day.mp4"
    yolo_night = REPO_ROOT / "Video Testing (Yolo Versions)" / "Video_Testing_Night.mp4"
    test_vid = REPO_ROOT / "test_video.mp4"

    sample_matches = [
        (
            "match_night_01",
            "Premier Division: FC Dynamo vs City Rovers",
            "2026-11-10",
            "Stamford Arena",
            "FC Dynamo",
            "City Rovers",
            "League",
            "Standard Jerseys",
            "Visible",
            1,
            1,
            1 if yolo_night.exists() else 0,
            str(yolo_night) if yolo_night.exists() else "",
            "Video_Testing_Night.mp4",
            420.37,
            30.0,
            12611,
            "completed",
            now,
        ),
        (
            "match_day_02",
            "Academy Cup: United Strikers vs West Coast",
            "2026-11-12",
            "Riverside Sports Complex",
            "United Strikers",
            "West Coast",
            "Tournament",
            "Standard Jerseys",
            "Visible",
            1,
            1,
            1 if yolo_day.exists() else 0,
            str(yolo_day) if yolo_day.exists() else "",
            "Video_Testing_Day.mp4",
            186.17,
            30.0,
            5585,
            "completed",
            now,
        ),
        (
            "match_bibs_03",
            "Tactical Scrimmage: Yellow Bibs vs Orange Bibs",
            "2026-11-15",
            "Training Ground Pitch 2",
            "Yellow Bibs",
            "Orange Bibs",
            "Training",
            "Training Bibs",
            "Partially Visible",
            0,
            1,
            1 if test_vid.exists() else 0,
            str(test_vid) if test_vid.exists() else "",
            "test_video.mp4",
            90.0,
            25.0,
            2250,
            "ready",
            now,
        ),
    ]

    cur.executemany(
        """
        INSERT OR REPLACE INTO matches (
            match_id, name, match_date, venue, team_a, team_b,
            competition_format, player_identification_conditions, jersey_number_visibility,
            roster_available, has_reference_images, video_uploaded, video_path, video_filename,
            video_duration_s, video_fps, video_frames, status, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        sample_matches,
    )
    conn.commit()
    conn.close()
    print(f"[OK] Seeded 3 development demo matches into {DB_PATH}.")


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    seed_demo(force=force_flag)

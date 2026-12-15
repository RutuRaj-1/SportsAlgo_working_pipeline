"""Comprehensive Prompt 06 tests: Roster, Tracklets, Crops, Swin6 Refs, Candidates, Review Lifecycle, Analytics & Live GPU E2E."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.identity import (
    IdentityDecisionState,
    RosterManager,
    build_reference_embedding_index,
    build_tracklet_representations,
    check_identity_staleness,
    classify_reference_suitability,
    compute_player_analytics,
    extract_tracklet_crops,
    generate_candidates_for_job,
    get_player_tracklet_associations,
    inspect_calibrator_safety,
    list_review_audit_history,
    run_identity_generation,
    submit_identity_decision,
)
from src.pipeline import get_pipeline_runner, reset_pipeline_runner_for_tests
from src.storage import (
    StorageConflictError,
    StorageNotFoundError,
    StorageValidationError,
    get_local_store,
    reset_local_store_cache,
)
from src.storage.schemas import JobStatus

REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_VIDEO_SRC = REPO_ROOT / "Video Testing (Yolo Versions)" / "Video_Testing_Day.mp4"
TEST_DETECTOR = REPO_ROOT / "Video Testing (Yolo Versions)" / "Models" / "YOLO26m" / "yolo26m.pt"
TEST_SWIN6 = REPO_ROOT / "models" / "reid" / "swin6_from_test2_220294995.pth.tar"
TEST_CHECKPOINT_SHA = "a" * 64


def _make_jpeg_bytes(w: int = 80, h: int = 180, color=(40, 120, 200)) -> bytes:
    img = np.full((h, w, 3), color, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _make_video_bytes(frames: int = 20, w: int = 320, h: int = 240, fps: float = 25.0) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "v.mp4"
        wr = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for i in range(frames):
            img = np.zeros((h, w, 3), dtype=np.uint8)
            cv2.rectangle(img, (20 + i * 3, 40), (70 + i * 3, 180), (0, 200, 80), -1)
            cv2.rectangle(img, (180, 50), (230, 190), (200, 80, 40), -1)
            wr.write(img)
        wr.release()
        return p.read_bytes()


def _unit_parts(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = rng.normal(size=(6, 512)).astype(np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True)
    return arr


def _make_synthetic_completed_job(
    store,
    match_id: str,
    *,
    job_id: str = "job_cv_01",
    rows_s9: list[dict],
    rows_s2b: list[dict],
    shuffle_s2b: bool = False,
) -> str:
    store.create_job(
        match_id,
        pipeline_id="deep_eiou_swin6",
        pipeline_name="SportsAlgo Deep-EIoU + Swin6 BPBReID",
        configuration={"reid_backend": "bpbreid_swin6_candidate", "reid_sha256": TEST_CHECKPOINT_SHA},
        job_id=job_id,
        status=JobStatus.COMPLETED,
        current_stage="Completed",
        progress_pct=100,
    )
    out_dir = store.get_job_output_dir(match_id, job_id)
    pd.DataFrame(rows_s9).to_parquet(out_dir / "stage_9_final.parquet", index=False)
    df_2b = pd.DataFrame(rows_s2b)
    if shuffle_s2b:
        df_2b = df_2b.sample(frac=1.0, random_state=7).reset_index(drop=True)
    df_2b.to_parquet(out_dir / "stage_2b_embeddings.parquet", index=False)
    (out_dir / "pipeline_manifest.json").write_text(
        json.dumps(
            {
                "match_id": match_id,
                "job_id": job_id,
                "pipeline_id": "deep_eiou_swin6",
                "reid_backend": "bpbreid_swin6_candidate",
                "reid_sha256": TEST_CHECKPOINT_SHA,
                "source_video_sha256": store.get_video_metadata(match_id).sha256,
                "artifacts": [
                    {"relative_path": name, "sha256": hashlib.sha256((out_dir / name).read_bytes()).hexdigest()}
                    for name in ("stage_2b_embeddings.parquet", "stage_9_final.parquet")
                ],
            }
        ),
        encoding="utf-8",
    )
    return job_id


class TestRosterManagement(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._prev = os.environ.get("SPORTSALGO_DATA_ROOT")
        os.environ["SPORTSALGO_DATA_ROOT"] = self._tmp.name
        reset_local_store_cache()
        self.store = get_local_store()
        self.roster = RosterManager(self.store)
        self.match = self.store.create_match(
            name="Roster Test",
            match_date="2026-12-06",
            venue="Pitch 1",
            team_a="Alpha FC",
            team_b="Beta United",
            competition_format="League",
            player_identification_conditions="Standard Jerseys",
        )

    def tearDown(self):
        reset_local_store_cache()
        if self._prev is None:
            os.environ.pop("SPORTSALGO_DATA_ROOT", None)
        else:
            os.environ["SPORTSALGO_DATA_ROOT"] = self._prev
        self._tmp.cleanup()

    def test_teams_players_duplicate_jersey_ref_link_and_archive(self):
        rm = self.roster.get_roster(self.match.match_id)
        self.assertEqual(len(rm.teams), 2)
        team_a = next(t for t in rm.teams if t.side == "team_a")

        # Invalid team rejected
        with self.assertRaises(StorageNotFoundError):
            self.roster.create_player(self.match.match_id, team_id="team_nonexistent", player_name="Ghost")

        p1 = self.roster.create_player(
            self.match.match_id, team_id=team_a.team_id, player_name="Alex Rivera", jersey_number="10", position="MID"
        )
        self.assertEqual(p1["jersey_conflicts"], [])

        # Duplicate player ID rejected
        with self.assertRaises(StorageConflictError):
            self.roster.create_player(
                self.match.match_id,
                team_id=team_a.team_id,
                player_name="Other",
                player_id=p1["player"]["player_id"],
            )

        # Duplicate jersey #10 on same team -> explicitly flagged without auto-resolution
        p2 = self.roster.create_player(
            self.match.match_id, team_id=team_a.team_id, player_name="Samir Khan", jersey_number="10"
        )
        self.assertEqual(len(p2["jersey_conflicts"]), 1)
        self.assertEqual(p2["jersey_conflicts"][0]["jersey_number"], "10")

        # Reference image association
        ref = self.store.save_reference_image(
            self.match.match_id,
            content=_make_jpeg_bytes(),
            original_filename="alex.jpg",
            category="Individual player photographs",
            team="Alpha FC",
        )
        linked = self.roster.associate_reference(self.match.match_id, p1["player"]["player_id"], ref.asset_id)
        self.assertIn(ref.asset_id, linked["player"]["reference_asset_ids"])

        # Archive without destroying review history
        self.store.save_review(
            self.match.match_id,
            track_id=5,
            action="manual_assign",
            assigned_player_id=p1["player"]["player_id"],
            assigned_player_name="Alex Rivera",
        )
        archived = self.roster.archive_player(self.match.match_id, p1["player"]["player_id"])
        self.assertEqual(archived["player"]["status"], "archived")
        self.assertEqual(len(self.store.list_reviews(self.match.match_id)), 1)


class TestTrackletsCropsReferencesCandidatesReviewAnalytics(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._prev = os.environ.get("SPORTSALGO_DATA_ROOT")
        os.environ["SPORTSALGO_DATA_ROOT"] = self._tmp.name
        reset_local_store_cache()
        self.store = get_local_store()
        self.roster = RosterManager(self.store)
        self.match = self.store.create_match(
            name="Identity E2E Unit",
            match_date="2026-12-06",
            venue=None,
            team_a="Home FC",
            team_b="Away FC",
            competition_format="League",
            player_identification_conditions="No Standard Kit",
        )
        self.store.save_uploaded_video_stream(
            self.match.match_id,
            stream=io.BytesIO(_make_video_bytes(20, fps=25.0)),
            original_filename="clip.mp4",
        )
        self.team_a = next(t for t in self.roster.list_teams(self.match.match_id) if t.side == "team_a")
        self.team_b = next(t for t in self.roster.list_teams(self.match.match_id) if t.side == "team_b")

    def tearDown(self):
        reset_local_store_cache()
        if self._prev is None:
            os.environ.pop("SPORTSALGO_DATA_ROOT", None)
        else:
            os.environ["SPORTSALGO_DATA_ROOT"] = self._prev
        self._tmp.cleanup()

    def test_shuffled_parquet_join_crops_bounds_and_isolation(self):
        emb_p1 = _unit_parts(101)
        rows_s9 = [
            # Track 1 spans frames 0..4 with a gap and a box extending outside the image.
            {"frame_id": 0, "track_id": 1, "x1": -10.0, "y1": 20.0, "x2": 50.0, "y2": 180.0, "conf": 0.9, "box_source": "original", "is_synthetic": False, "track_confidence": 0.9, "src_det_idx": 0},
            {"frame_id": 1, "track_id": 1, "x1": 25.0, "y1": 25.0, "x2": 75.0, "y2": 175.0, "conf": 0.85, "box_source": "original", "is_synthetic": False, "track_confidence": 0.88, "src_det_idx": 0},
            {"frame_id": 4, "track_id": 1, "x1": 30.0, "y1": 30.0, "x2": 80.0, "y2": 180.0, "conf": 0.82, "box_source": "original", "is_synthetic": False, "track_confidence": 0.86, "src_det_idx": 1},
            # Track 2 is appearance-starved (0 valid embeddings) & has invalid tiny crop box in frame 0
            {"frame_id": 0, "track_id": 2, "x1": 5.0, "y1": 5.0, "x2": 5.5, "y2": 5.5, "conf": 0.4, "box_source": "original", "is_synthetic": False, "track_confidence": 0.4, "src_det_idx": 1},
            {"frame_id": 3, "track_id": 2, "x1": 180.0, "y1": 50.0, "x2": 230.0, "y2": 190.0, "conf": 0.6, "box_source": "original", "is_synthetic": False, "track_confidence": 0.6, "src_det_idx": 0},
        ]
        rows_s2b = [
            {"frame_id": 0, "det_idx": 0, "embedding": emb_p1.reshape(-1), "part_visibility": np.zeros(6, dtype=np.float32), "embed_valid": True, "embed_skip_reason": ""},
            {"frame_id": 1, "det_idx": 0, "embedding": emb_p1.reshape(-1), "part_visibility": np.zeros(6, dtype=np.float32), "embed_valid": True, "embed_skip_reason": ""},
            {"frame_id": 4, "det_idx": 1, "embedding": emb_p1.reshape(-1), "part_visibility": np.zeros(6, dtype=np.float32), "embed_valid": True, "embed_skip_reason": ""},
            {"frame_id": 0, "det_idx": 1, "embedding": None, "part_visibility": None, "embed_valid": False, "embed_skip_reason": "below_min_height"},
            {"frame_id": 3, "det_idx": 0, "embedding": None, "part_visibility": None, "embed_valid": False, "embed_skip_reason": "below_min_height"},
        ]
        jid = _make_synthetic_completed_job(self.store, self.match.match_id, rows_s9=rows_s9, rows_s2b=rows_s2b, shuffle_s2b=True)
        idx = build_tracklet_representations(self.match.match_id, jid, store=self.store)
        self.assertEqual(idx["tracklet_count"], 2)
        t1 = next(t for t in idx["tracklets"] if t["original_track_id"] == 1)
        t2 = next(t for t in idx["tracklets"] if t["original_track_id"] == 2)
        self.assertEqual(t1["embedding_provenance"]["appearance_status"], "READY")
        self.assertEqual(t1["embedding_provenance"]["valid_embedding_count"], 3)
        self.assertEqual(t1["internal_gap_count"], 1)
        self.assertEqual(t2["embedding_provenance"]["appearance_status"], "APPEARANCE_STARVED")

        crop_res = extract_tracklet_crops(self.match.match_id, jid, store=self.store)
        self.assertEqual(crop_res["crops_extracted"], 1)
        self.assertEqual(crop_res["rejected_observation_counts"]["CROP_OUT_OF_BOUNDS"], 1)
        self.assertEqual(crop_res["rejected_observation_counts"]["LOW_RESOLUTION"], 1)

    def test_reference_suitability_invalidation_and_checkpoint_mismatch(self):
        plr = self.roster.create_player(self.match.match_id, team_id=self.team_a.team_id, player_name="Lucas")
        pid = plr["player"]["player_id"]

        r_full = self.store.save_reference_image(
            self.match.match_id, content=_make_jpeg_bytes(80, 180), original_filename="full.jpg", category="Individual player photographs"
        )
        r_partial = self.store.save_reference_image(
            self.match.match_id, content=_make_jpeg_bytes(120, 80), original_filename="partial.jpg", category="Individual player photographs"
        )
        r_face = self.store.save_reference_image(
            self.match.match_id, content=_make_jpeg_bytes(100, 100), original_filename="face.jpg", category="Face close-ups"
        )
        r_kit = self.store.save_reference_image(
            self.match.match_id, content=_make_jpeg_bytes(120, 140), original_filename="kit.jpg", category="Jersey front photographs"
        )
        r_bad = self.store.save_reference_image(
            self.match.match_id, content=_make_jpeg_bytes(80, 160), original_filename="corrupt.jpg", category="Individual player photographs"
        )
        self.store.safe_resolve(r_bad.relative_path).write_bytes(b"NOT_AN_IMAGE")

        self.roster.update_player(self.match.match_id, pid, reference_asset_ids=[r_full.asset_id, r_partial.asset_id, r_face.asset_id, r_kit.asset_id, r_bad.asset_id])

        jid = _make_synthetic_completed_job(
            self.store,
            self.match.match_id,
            rows_s9=[{"frame_id": 0, "track_id": 1, "x1": 20.0, "y1": 40.0, "x2": 70.0, "y2": 180.0, "conf": 0.9, "box_source": "original", "is_synthetic": False, "track_confidence": 0.9, "src_det_idx": 0}],
            rows_s2b=[{"frame_id": 0, "det_idx": 0, "embedding": _unit_parts(1).reshape(-1), "part_visibility": np.zeros(6, dtype=np.float32), "embed_valid": True, "embed_skip_reason": ""}],
        )

        # Incompatible checkpoint sha must be refused when no custom extractor used
        man_err = build_reference_embedding_index(
            self.match.match_id, jid, store=self.store, expected_checkpoint_sha256="incompatible_ckpt_sha"
        )
        self.assertEqual(man_err["valid_feature_count"], 0)
        self.assertIsNotNone(man_err["swin6_runtime_error"])

        # With deterministic extractor representing matching Swin6 model
        man = build_reference_embedding_index(
            self.match.match_id,
            jid,
            store=self.store,
            expected_checkpoint_sha256=TEST_CHECKPOINT_SHA,
            feature_extractor=lambda _img: (_unit_parts(77), np.zeros(6, dtype=np.float32)),
        )
        by_asset = {r["asset_id"]: r for r in man["records"]}
        self.assertEqual(by_asset[r_full.asset_id]["suitability"], "suitable_full_body")
        self.assertTrue(by_asset[r_full.asset_id]["embed_valid"])
        self.assertEqual(by_asset[r_partial.asset_id]["suitability"], "partial_body")
        self.assertTrue(by_asset[r_partial.asset_id]["embed_valid"])
        self.assertEqual(by_asset[r_face.asset_id]["suitability"], "face_closeup")
        self.assertFalse(by_asset[r_face.asset_id]["embed_valid"])
        self.assertEqual(by_asset[r_kit.asset_id]["suitability"], "team_or_kit_reference")
        self.assertFalse(by_asset[r_kit.asset_id]["embed_valid"])
        self.assertEqual(by_asset[r_bad.asset_id]["suitability"], "corrupt_or_missing")
        self.assertFalse(by_asset[r_bad.asset_id]["embed_valid"])

        # Modify file bytes -> invalidates stale derived feature cleanly on rebuild
        self.store.safe_resolve(r_full.relative_path).write_bytes(_make_jpeg_bytes(80, 180, color=(99, 99, 99)))
        man2 = build_reference_embedding_index(
            self.match.match_id,
            jid,
            store=self.store,
            expected_checkpoint_sha256=TEST_CHECKPOINT_SHA,
            feature_extractor=lambda _img: (_unit_parts(88), np.zeros(6, dtype=np.float32)),
        )
        self.assertGreaterEqual(man2["invalidated_stale_count"], 1)

    def test_candidates_ambiguity_starved_calibrator_review_and_analytics_union(self):
        safety = inspect_calibrator_safety()
        self.assertFalse(safety["match_calibrator_fitted"])
        self.assertEqual(safety["calibrator_decision_state"], "NOT_CALIBRATED")
        self.assertEqual(safety["global_reconciliation_mode"], "SHADOW_MODE")
        self.assertFalse(safety["auto_confirm_enabled"])

        # Create 2 players with very similar refs to test strong vs ambiguous ranking
        v_a = _unit_parts(10)
        # Slightly perturbed clone of v_a (cosine ~0.999) + orthogonal vector
        v_a_near = v_a.copy()
        v_a_near[:, 0] += 0.02
        v_a_near /= np.linalg.norm(v_a_near, axis=1, keepdims=True)
        v_b = _unit_parts(99)

        p1 = self.roster.create_player(self.match.match_id, team_id=self.team_a.team_id, player_name="Player One", jersey_number="7")["player"]
        p2 = self.roster.create_player(self.match.match_id, team_id=self.team_b.team_id, player_name="Player Two", jersey_number="9")["player"]

        ref1 = self.store.save_reference_image(self.match.match_id, content=_make_jpeg_bytes(color=(10, 10, 10)), original_filename="p1.jpg", category="Individual player photographs")
        ref2 = self.store.save_reference_image(self.match.match_id, content=_make_jpeg_bytes(color=(20, 20, 20)), original_filename="p2.jpg", category="Individual player photographs")
        self.roster.associate_reference(self.match.match_id, p1["player_id"], ref1.asset_id)
        self.roster.associate_reference(self.match.match_id, p2["player_id"], ref2.asset_id)

        # Track 1: frames 0..4, strong match to v_a
        # Track 2: frames 6..9, strong match to v_a (disjoint continuation for same player!)
        # Track 3: frames 2..5, overlaps Track 1 in frames 2..4!
        # Track 4: frames 10..12, appearance-starved!
        rows_s9 = []
        rows_s2b = []
        for f in [0, 1, 2, 3, 4]:
            rows_s9.append({"frame_id": f, "track_id": 1, "x1": 20.0, "y1": 40.0, "x2": 70.0, "y2": 180.0, "conf": 0.9, "box_source": "original", "is_synthetic": False, "track_confidence": 0.9, "src_det_idx": 0})
            rows_s2b.append({"frame_id": f, "det_idx": 0, "embedding": v_a.reshape(-1), "part_visibility": np.zeros(6, dtype=np.float32), "embed_valid": True, "embed_skip_reason": ""})
        for f in [6, 7, 8, 9]:
            rows_s9.append({"frame_id": f, "track_id": 2, "x1": 30.0, "y1": 45.0, "x2": 80.0, "y2": 185.0, "conf": 0.88, "box_source": "original", "is_synthetic": False, "track_confidence": 0.88, "src_det_idx": 1})
            rows_s2b.append({"frame_id": f, "det_idx": 1, "embedding": v_a.reshape(-1), "part_visibility": np.zeros(6, dtype=np.float32), "embed_valid": True, "embed_skip_reason": ""})
        for f in [2, 3, 4, 5]:
            rows_s9.append({"frame_id": f, "track_id": 3, "x1": 180.0, "y1": 50.0, "x2": 230.0, "y2": 190.0, "conf": 0.85, "box_source": "original", "is_synthetic": False, "track_confidence": 0.85, "src_det_idx": 2})
            rows_s2b.append({"frame_id": f, "det_idx": 2, "embedding": v_b.reshape(-1), "part_visibility": np.zeros(6, dtype=np.float32), "embed_valid": True, "embed_skip_reason": ""})
        for f in [10, 11, 12]:
            rows_s9.append({"frame_id": f, "track_id": 4, "x1": 100.0, "y1": 80.0, "x2": 120.0, "y2": 130.0, "conf": 0.5, "box_source": "original", "is_synthetic": False, "track_confidence": 0.5, "src_det_idx": 3})
            rows_s2b.append({"frame_id": f, "det_idx": 3, "embedding": None, "part_visibility": None, "embed_valid": False, "embed_skip_reason": "below_min_height"})

        jid = _make_synthetic_completed_job(self.store, self.match.match_id, rows_s9=rows_s9, rows_s2b=rows_s2b)

        def _fake_extractor(img_bgr):
            # ref1 color ~(10,10,10) -> v_a; ref2 color ~(20,20,20) -> v_a_near (triggers ambiguity!)
            mean_b = float(img_bgr[:, :, 0].mean())
            if mean_b < 15.0:
                return v_a, np.zeros(6, dtype=np.float32)
            return v_a_near, np.zeros(6, dtype=np.float32)

        bundle = run_identity_generation(self.match.match_id, jid, store=self.store, feature_extractor=_fake_extractor)
        props = {p["original_track_id"]: p for p in bundle["candidates_summary"]["tracklet_proposals"]}
        self.assertEqual(len(props[1]["candidates"]), 2)
        self.assertEqual(props[1]["candidates"][0]["candidate_player_id"], p1["player_id"])
        self.assertTrue(props[1]["ambiguity_detected"])
        self.assertEqual(len(props[4]["candidates"]), 0)  # starved -> 0 auto candidates!

        # Human Review Lifecycle Enforcement
        top_cand_id = props[1]["candidates"][0]["candidate_id"]
        # Rejecting Track 1 candidate for Player Two
        cand_p2_id = props[1]["candidates"][1]["candidate_id"]
        submit_identity_decision(self.match.match_id, job_id=jid, track_id=1, action="reject", candidate_id=cand_p2_id, store=self.store)
        with self.assertRaises(StorageConflictError):
            # Rejected candidate cannot silently become confirmed
            submit_identity_decision(self.match.match_id, job_id=jid, track_id=1, action="confirm", candidate_id=cand_p2_id, store=self.store)

        # Confirm Track 1 -> Player One
        submit_identity_decision(self.match.match_id, job_id=jid, track_id=1, action="confirm", candidate_id=top_cand_id, reviewer="Lead Analyst", store=self.store)
        # Disjoint Track 2 -> same Player One allowed!
        submit_identity_decision(self.match.match_id, job_id=jid, track_id=2, action="manual_assign", player_id=p1["player_id"], store=self.store)

        # Plain confirm/manual_assign on already-confirmed Track 1 must fail -> requires explicit reassign
        with self.assertRaises(StorageConflictError):
            submit_identity_decision(self.match.match_id, job_id=jid, track_id=1, action="manual_assign", player_id=p2["player_id"], store=self.store)

        # Simultaneous overlapping Track 3 (frames 2..5 overlaps Track 1 frames 0..4) -> blocked unless acknowledged
        with self.assertRaises(StorageConflictError):
            submit_identity_decision(self.match.match_id, job_id=jid, track_id=3, action="manual_assign", player_id=p1["player_id"], store=self.store)

        # Assign Track 3 with acknowledge_overlap=True to test analytics zero-double-counting!
        submit_identity_decision(self.match.match_id, job_id=jid, track_id=3, action="manual_assign", player_id=p1["player_id"], acknowledge_overlap=True, store=self.store)
        # Reassign Track 3 away to Player Two -> preserves previous audit history!
        reasg = submit_identity_decision(self.match.match_id, job_id=jid, track_id=3, action="reassign", player_id=p2["player_id"], notes="Separate player on wing", store=self.store)
        self.assertIsNotNone(reasg["previous_decision_id"])

        # Re-assign Track 3 back to Player One WITH acknowledge_overlap just to assert strict union-of-frames dedup!
        submit_identity_decision(self.match.match_id, job_id=jid, track_id=3, action="reassign", player_id=p1["player_id"], acknowledge_overlap=True, store=self.store)
        submit_identity_decision(self.match.match_id, job_id=jid, track_id=4, action="mark_unknown", store=self.store)

        # Verify restart persistence across fresh cache
        reset_local_store_cache()
        hist = list_review_audit_history(self.match.match_id, job_id=jid, store=get_local_store())
        self.assertGreaterEqual(len(hist), 6)
        assocs = get_player_tracklet_associations(self.match.match_id, jid, store=get_local_store())
        self.assertEqual(len(assocs[p1["player_id"]]), 3)  # Tracks 1, 2, 3 associated to Player One

        # Analytics no-double-count verification:
        # Track 1 (5 frames: 0..4) + Track 2 (4 frames: 6..9) + Track 3 (4 frames: 2..5)
        # Raw sum = 13 frames; True union = {0,1,2,3,4,5,6,7,8,9} = 10 unique frames!
        analytics = compute_player_analytics(self.match.match_id, jid, store=get_local_store())
        p1_an = next(p for p in analytics["per_player"] if p["player_id"] == p1["player_id"])
        self.assertEqual(p1_an["raw_sum_frames_before_dedup"], 13)
        self.assertEqual(p1_an["total_unique_observed_frames"], 10)
        self.assertAlmostEqual(p1_an["observed_player_duration_s"], 10 / 25.0, places=3)
        self.assertFalse(p1_an["time_on_pitch_estimated"])
        self.assertGreater(len(p1_an["overlapping_tracklet_pairs"]), 0)

        # Staleness check: modify roster -> stale flag flips True!
        self.roster.create_player(self.match.match_id, team_id=self.team_a.team_id, player_name="Late Sub")
        stale = check_identity_staleness(self.match.match_id, jid, store=self.store)
        self.assertTrue(stale["is_stale"])

        # Missing/unavailable FPS never substitutes an assumed FPS
        vid_meta_path = self.store.safe_resolve(Path("matches") / self.match.match_id / "input" / "video" / "video_metadata.json")
        vmeta = json.loads(vid_meta_path.read_text(encoding="utf-8"))
        vmeta["fps"] = None
        vid_meta_path.write_text(json.dumps(vmeta), encoding="utf-8")
        analytics_no_fps = compute_player_analytics(self.match.match_id, jid, store=get_local_store())
        self.assertFalse(analytics_no_fps["fps_available"])
        self.assertIsNone(analytics_no_fps["per_player"][0]["observed_player_duration_s"])


class TestLiveGpuIdentityE2E(unittest.TestCase):
    @unittest.skipUnless(TEST_VIDEO_SRC.is_file() and TEST_DETECTOR.is_file() and TEST_SWIN6.is_file(), "Real video or checkpoints unavailable")
    def test_full_api_identity_pipeline_with_real_swin6_references(self):
        with tempfile.TemporaryDirectory() as td:
            prev_root = os.environ.get("SPORTSALGO_DATA_ROOT")
            os.environ["SPORTSALGO_DATA_ROOT"] = td
            reset_local_store_cache()
            reset_pipeline_runner_for_tests(wait=True)
            try:
                from src.server import app

                client = TestClient(app)

                # Extract 45-frame real match video excerpt
                with tempfile.TemporaryDirectory() as vtd:
                    vpath = Path(vtd) / "real_45f.mp4"
                    cap = cv2.VideoCapture(str(TEST_VIDEO_SRC))
                    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 300)
                    wr = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                    for _ in range(45):
                        ok, frm = cap.read()
                        if not ok:
                            break
                        wr.write(frm)
                    wr.release()
                    cap.release()
                    video_bytes = vpath.read_bytes()

                m = client.post(
                    "/api/matches",
                    json={
                        "name": "Prompt 06 Real GPU E2E",
                        "match_date": "2026-12-06",
                        "team_a": "White Kit",
                        "team_b": "Blue Kit",
                        "competition_format": "League",
                        "player_identification_conditions": "Standard Jerseys",
                    },
                ).json()
                m_id = m["match_id"]

                client.post(f"/api/matches/{m_id}/video", files={"video": ("real_45f.mp4", video_bytes, "video/mp4")})
                ana = client.post(f"/api/matches/{m_id}/input-analysis", json={"sync": True})
                self.assertEqual(ana.status_code, 200)

                proc = client.post(
                    f"/api/matches/{m_id}/process",
                    json={
                        "pipeline_id": "deep_eiou_swin6",
                        "parameters": {
                            "detector_model_path": "Video Testing (Yolo Versions)/Models/YOLO26m/yolo26m.pt",
                            "reid_backend": "bpbreid_swin6_candidate",
                        },
                    },
                )
                self.assertEqual(proc.status_code, 200)
                job_id = proc.json()["job_id"]
                get_pipeline_runner().wait_for_job(job_id, timeout=180)
                self.assertEqual(client.get(f"/api/jobs/{job_id}").json()["status"], "completed")

                # Build tracklets + crops first, then inspect real extracted player crop to simulate a player reference photo
                gen1 = client.post(f"/api/matches/{m_id}/identity/generate", json={"job_id": job_id, "sync": True})
                self.assertEqual(gen1.status_code, 200)
                trks = gen1.json()["tracklets_index"]["tracklets"]
                self.assertGreater(len(trks), 0)

                # Pick a crop from tracklet #0, upload as reference portrait linked to Roster Player
                first_trk = next(t for t in trks if t["crops"] and t["crops"][0]["extraction_status"] == "ok")
                crop_rel = first_trk["crops"][0]["relative_path"]
                crop_resp = client.get(f"/api/matches/{m_id}/jobs/{job_id}/identity/crop/{crop_rel}")
                self.assertEqual(crop_resp.status_code, 200)

                roster_resp = client.get(f"/api/matches/{m_id}/roster").json()
                team_a_id = roster_resp["teams"][0]["team_id"]
                plr_res = client.post(
                    f"/api/matches/{m_id}/players",
                    json={"team_id": team_a_id, "player_name": "E2E Verified Player", "jersey_number": "10"},
                ).json()["player"]

                up_ref = client.post(
                    f"/api/matches/{m_id}/reference-images",
                    data={"category": "Individual player photographs", "team": "White Kit", "player_name": "E2E Verified Player"},
                    files={"file": ("player_portrait.jpg", crop_resp.content, "image/jpeg")},
                ).json()
                client.post(f"/api/matches/{m_id}/players/{plr_res['player_id']}/references", json={"asset_id": up_ref["image_id"]})

                # Re-run identity generation now using REAL Swin6 BPBReID reference embedding on GPU!
                gen2 = client.post(f"/api/matches/{m_id}/identity/generate", json={"job_id": job_id, "sync": True}).json()
                self.assertGreaterEqual(gen2["manifest"]["counts"]["valid_reference_features"], 1)
                self.assertGreater(gen2["manifest"]["counts"]["tracklets_with_candidates"], 0)

                trk_list = client.get(f"/api/matches/{m_id}/tracklets").json()
                self.assertTrue(trk_list["initialized"])
                target_t = next(t for t in trk_list["tracklets"] if t["track_id"] == first_trk["original_track_id"])
                top_cand = target_t["candidates"][0]
                self.assertGreater(top_cand["appearance_similarity_mean"], 0.70)

                # Operator confirms top candidate via API -> query analytics
                rev = client.post(
                    f"/api/matches/{m_id}/reviews",
                    json={
                        "job_id": job_id,
                        "track_id": target_t["track_id"],
                        "action": "confirm",
                        "candidate_id": top_cand["candidate_id"],
                        "reviewer": "Founder QA",
                    },
                )
                self.assertEqual(rev.status_code, 200)
                self.assertEqual(rev.json()["lifecycle_state"], "CONFIRMED")

                an_res = client.get(f"/api/matches/{m_id}/player-analytics?job_id={job_id}").json()
                self.assertEqual(an_res["summary"]["verified_players_count"], 1)
                self.assertGreater(an_res["per_player"][0]["observed_player_duration_s"], 0.0)
                self.assertFalse(an_res["metric_integrity"]["time_on_pitch_supported"])
            finally:
                reset_pipeline_runner_for_tests(wait=True)
                reset_local_store_cache()
                if prev_root is None:
                    os.environ.pop("SPORTSALGO_DATA_ROOT", None)
                else:
                    os.environ["SPORTSALGO_DATA_ROOT"] = prev_root


if __name__ == "__main__":
    unittest.main()

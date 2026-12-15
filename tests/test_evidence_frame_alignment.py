"""
Phase 4.1 — D19: evidence crops must come from the exact decoded frame of their detection.

Fixture: a small real MP4 whose every frame has a unique texture (frame 40 is blank, so it is BLURRY), with real
Stage 9 / Stage 2b artifacts. The reference for every published crop is an independent SEQUENTIAL decode of the
same file (the decode order of Stage 1 and Stage 2b) cut with the production crop geometry and JPEG encoder.

`SeekLyingCapture` reproduces the variable-frame-rate defect measured on the daytime match: a frame-index seek lands
on another frame while the capture still reports the requested index. No ffmpeg / PyAV is available here to author a
true VFR file; the real VFR proof is the scratch-copy validation of `match_9eacf882` (audit §20).

A VFR seek defect: old seek logic fails, new extraction exact   B CFR alignment       C detection-key consistency
D several crops per frame    E sparse frames    F input order irrelevant    G missing frame -> no substitution
H quality gates on the correct image    I synthetic-only    J seek-era manifests / checkpoints never reused,
dependent memory and runs invalidated    L determinism    M one sequential pass, no seeks
(K background restart/resume: tests/test_identity_generation_jobs.py::test_c_d_i_kill_restart_resume..., which
exercises this same extraction path through a killed real worker.)
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

import src.identity.tracklet_crops as tc
from src.identity.evidence_contracts import EVIDENCE_MANIFEST, EvidenceManifest, EvidencePolicy
from src.identity.evidence_provenance import artifact_hash
from src.pipeline.image_artifacts import encode_jpeg
from src.storage import LocalStorageService
from src.storage.schemas import JobStatus

N_FRAMES, W, H, FPS = 100, 320, 240, 25
BLANK = 40
REAL_CAPTURE = cv2.VideoCapture


def _frame(fid):
    if fid == BLANK:
        return np.full((H, W, 3), 128, np.uint8)
    return np.random.default_rng(1000 + fid).integers(0, 255, (H, W, 3), dtype=np.uint8)


def _rows():
    rows = []

    def add(track, fid, det, box, synthetic=False):
        x1, y1, x2, y2 = box
        rows.append({"track_id": track, "frame_id": fid, "src_det_idx": det, "is_synthetic": synthetic, "conf": 0.9,
                     "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                     "box_source": "backfill" if synthetic else "original", "track_confidence": 0.9})
    for fid in range(0, N_FRAMES, 5):                      # D: tracks 1 and 2 share every frame
        add(1, fid, 1, (10.4, 10.2, 70.7, 125.9))
        add(2, fid, 2, (100.0, 12.0, 160.0, 126.0))
    add(3, 3, 3, (200.0, 20.0, 260.0, 135.0))              # E: sparse, far apart
    add(3, 95, 3, (201.0, 21.0, 261.0, 136.0))
    add(4, 10, 4, (250.0, 30.0, 300.0, 140.0), synthetic=True)  # I: synthetic-only
    add(4, 11, 4, (250.0, 30.0, 300.0, 140.0), synthetic=True)
    for fid in (97, 98, 99, 120):                           # G: frame 120 does not exist (100 frames)
        add(5, fid, 5, (30.0, 100.0, 90.0, 220.0))
    return rows


def _build(tmp_path: Path, rows=None, name="store"):
    tmp_path.mkdir(parents=True, exist_ok=True)
    video = tmp_path / f"{name}.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for fid in range(N_FRAMES):
        writer.write(_frame(fid))
    writer.release()
    store = LocalStorageService(tmp_path / name)
    match = store.create_match(name="Align", team_a="A", team_b="B", match_date=None, venue=None,
                               competition_format="League", player_identification_conditions="Standard Jerseys")
    mid, jid = match.match_id, "job_align"
    store.save_uploaded_video_stream(mid, stream=io.BytesIO(video.read_bytes()), original_filename="align.mp4")
    store.create_job(mid, pipeline_id="deep_eiou_swin6", pipeline_name="test", configuration={"reid_sha256": "a" * 64},
                     job_id=jid, status=JobStatus.COMPLETED)
    output = store.get_job_output_dir(mid, jid)
    rows = rows if rows is not None else _rows()
    pd.DataFrame(rows).to_parquet(output / "stage_9_final.parquet")
    emb = []
    for row in rows:
        vector = np.zeros(3072, np.float32)
        vector[(row["frame_id"] * 7 + row["src_det_idx"]) % 3072] = 1
        emb.append({"frame_id": row["frame_id"], "det_idx": row["src_det_idx"], "embed_valid": True,
                    "embed_skip_reason": "", "embedding": vector, "part_visibility": np.zeros(6, np.float32)})
    pd.DataFrame(emb).to_parquet(output / "stage_2b_embeddings.parquet")
    sha = store.get_video_metadata(mid).sha256
    names = ["stage_9_final.parquet", "stage_2b_embeddings.parquet"]
    (output / "pipeline_manifest.json").write_text(json.dumps({
        "match_id": mid, "job_id": jid, "source_video_sha256": sha, "reid_sha256": "a" * 64,
        "artifacts": [{"relative_path": n, "sha256": artifact_hash(output / n)} for n in names]}), encoding="utf-8")
    return store, mid, jid, output


def _reference(store, mid, output, manifest):
    """Independent sequential decode + production crop geometry/encoding -> {(frame, det): (sha, pts)}."""
    cap = REAL_CAPTURE(str(store.get_match_video_abs_path(mid)))
    frames, pts = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
        pts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
    cap.release()
    out = {}
    for track in manifest.tracklets:
        for s in track.samples:
            x1, y1, x2, y2 = s.bbox
            crop = frames[s.frame_id][math.floor(y1):math.ceil(y2), math.floor(x1):math.ceil(x2)]
            md = manifest.policy.preview_max_dim or 480
            if max(crop.shape[:2]) > md:
                sc = md / max(crop.shape[:2])
                crop = cv2.resize(crop, (max(1, round(crop.shape[1] * sc)), max(1, round(crop.shape[0] * sc))),
                                  interpolation=cv2.INTER_AREA)
            out[(s.frame_id, s.src_det_idx)] = (hashlib.sha256(encode_jpeg(crop, 92)).hexdigest(), pts[s.frame_id])
    return out


def _manifest(output):
    return EvidenceManifest.model_validate_json((output / EVIDENCE_MANIFEST).read_bytes())


def _assert_aligned(store, mid, output):
    manifest = _manifest(output)
    ref = _reference(store, mid, output, manifest)
    samples = [s for t in manifest.tracklets for s in t.samples]
    assert samples
    for s in samples:
        sha, pts = ref[(s.frame_id, s.src_det_idx)]
        assert s.crop_sha256 == sha, (s.frame_id, s.src_det_idx)
        assert artifact_hash(output / "identity" / s.crop_relative_path) == sha
        assert s.timestamp_source == "decoder_pts" and s.timestamp_seconds == pytest.approx(pts, abs=1e-9)
    return manifest


class SeekLyingCapture:
    """Real decoder; a frame-index seek lands OFFSET frames early while the position still reports the request."""
    OFFSET = 3
    instances: list = []

    def __init__(self, path):
        self.cap = REAL_CAPTURE(path)
        self.reads = 0
        self.seeks = 0
        self.lie = None
        SeekLyingCapture.instances.append(self)

    def isOpened(self):
        return self.cap.isOpened()

    def get(self, prop):
        if prop == cv2.CAP_PROP_POS_FRAMES and self.lie is not None:
            return float(self.lie)
        return self.cap.get(prop)

    def set(self, prop, value):
        self.seeks += 1
        if prop == cv2.CAP_PROP_POS_FRAMES:
            self.lie = int(value)
            return self.cap.set(prop, max(0, int(value) - self.OFFSET))
        return self.cap.set(prop, value)

    def read(self):
        self.reads += 1
        ok, frame = self.cap.read()
        if self.lie is not None:
            self.lie += 1
        return ok, frame

    def release(self):
        self.cap.release()


def _old_seek_read(capture, frame_id):
    """The removed pre-4.1 `_read_frame`, kept here only as the defect reference."""
    if not capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id):
        return None
    ok, frame = capture.read()
    if not ok or frame is None or not frame.size or capture.get(cv2.CAP_PROP_POS_FRAMES) != frame_id + 1:
        return None
    return frame


@pytest.fixture()
def job(tmp_path):
    return _build(tmp_path)


def test_a_m_vfr_seek_defect_is_reproduced_and_extraction_is_immune(job, monkeypatch):
    store, mid, jid, output = job
    path = str(store.get_match_video_abs_path(mid))
    # The defect: the old guard passes while the pixels are from another frame.
    lying = SeekLyingCapture(path)
    wrong = _old_seek_read(lying, 50)
    seq = REAL_CAPTURE(path)
    for _ in range(51):
        ok, correct = seq.read()
    seq.release()
    assert wrong is not None and not np.array_equal(wrong, correct)
    lying.release()
    # The fix: extraction never seeks, reads the file once, and every crop matches the sequential reference.
    SeekLyingCapture.instances.clear()
    monkeypatch.setattr(tc.cv2, "VideoCapture", SeekLyingCapture)
    tc.extract_tracklet_crops(mid, jid, store=store)
    monkeypatch.undo()
    assert len(SeekLyingCapture.instances) == 1          # M: one capture for the whole job
    cap = SeekLyingCapture.instances[0]
    assert cap.seeks == 0                                 # M: no frame-index seek
    assert cap.reads <= N_FRAMES + 1                      # M: a single forward pass (+1 failed read at EOF)
    _assert_aligned(store, mid, output)
    assert _manifest(output).extraction_algorithm == "sequential_decode_v2"


def test_b_c_d_e_cfr_alignment_keys_shared_and_sparse_frames(job):
    store, mid, jid, output = job
    tc.extract_tracklet_crops(mid, jid, store=store)
    manifest = _assert_aligned(store, mid, output)                                    # B
    s9 = pd.read_parquet(output / "stage_9_final.parquet")
    s2b = pd.read_parquet(output / "stage_2b_embeddings.parquet")
    keys = {(int(r.frame_id), int(r.det_idx)) for r in s2b[s2b.embed_valid].itertuples()}
    by_id = {t.source_track_id: t for t in manifest.tracklets}
    for track in manifest.tracklets:                                                  # C
        for s in track.samples:
            row = s9[(s9.track_id == track.source_track_id) & (s9.frame_id == s.frame_id)].iloc[0]
            assert int(row.src_det_idx) == s.src_det_idx and not bool(row.is_synthetic)
            assert s.bbox == pytest.approx((row.x1, row.y1, row.x2, row.y2))
            assert (s.frame_id, s.src_det_idx) in keys
    shared = {s.frame_id for s in by_id[1].samples} & {s.frame_id for s in by_id[2].samples}
    assert shared                                                                      # D: same frames, both exact
    assert sorted(s.frame_id for s in by_id[3].samples) == [3, 95]                     # E


def test_f_l_input_order_does_not_change_deterministic_evidence(tmp_path):
    rows = _rows()
    store_a, mid_a, jid_a, out_a = _build(tmp_path / "a", rows)
    shuffled = [rows[i] for i in np.random.default_rng(7).permutation(len(rows))]
    # Same inputs (identical match/job IDs are required for identical bytes): copy store A, rewrite Stage 9 shuffled.
    shutil.copytree(store_a.root, tmp_path / "b_store")
    store_b = LocalStorageService(tmp_path / "b_store")
    out_b = store_b.get_job_output_dir(mid_a, jid_a)
    pd.DataFrame(shuffled).to_parquet(out_b / "stage_9_final.parquet")
    pipeline = json.loads((out_b / "pipeline_manifest.json").read_bytes())
    for item in pipeline["artifacts"]:
        item["sha256"] = artifact_hash(out_b / item["relative_path"])
    (out_b / "pipeline_manifest.json").write_text(json.dumps(pipeline), encoding="utf-8")
    tc.extract_tracklet_crops(mid_a, jid_a, store=store_a)
    tc.extract_tracklet_crops(mid_a, jid_a, store=store_b)
    a, b = _manifest(out_a), _manifest(out_b)
    assert a.tracklets == b.tracklets and a.crop_count == b.crop_count
    # L: identical inputs give identical bytes (re-run on A after clearing outputs reproduces the SHA).
    first = artifact_hash(out_a / EVIDENCE_MANIFEST)
    shutil.rmtree(out_a / "identity")
    tc.extract_tracklet_crops(mid_a, jid_a, store=store_a)
    assert artifact_hash(out_a / EVIDENCE_MANIFEST) == first


def test_g_h_i_missing_frame_quality_and_synthetic(job, monkeypatch):
    store, mid, jid, output = job
    monkeypatch.setattr(tc.cv2, "VideoCapture", SeekLyingCapture)  # seeks would lie; extraction must not care
    tc.extract_tracklet_crops(mid, jid, store=store, policy=EvidencePolicy(candidates_per_region=10))
    monkeypatch.undo()
    manifest = _assert_aligned(store, mid, output)
    by_id = {t.source_track_id: t for t in manifest.tracklets}
    assert 120 not in {s.frame_id for s in by_id[5].samples}                          # G: no substitution
    assert by_id[5].rejected_observation_counts.get("FRAME_DECODE_FAILED") == 1
    assert by_id[5].samples                                                            # its real frames still work
    for track_id in (1, 2):                                                            # H: blank frame 40 is BLURRY
        assert BLANK not in {s.frame_id for s in by_id[track_id].samples}
        assert by_id[track_id].rejected_observation_counts.get("BLURRY", 0) >= 1
    assert by_id[4].evidence_status == "NO_GENUINE_OBSERVATIONS" and not by_id[4].samples  # I


def test_j_seek_era_manifests_and_checkpoints_are_never_reused(job):
    store, mid, jid, output = job
    tc.extract_tracklet_crops(mid, jid, store=store)
    corrected = (output / EVIDENCE_MANIFEST).read_bytes()
    # A pre-4.1 (seek-era) manifest: identical content, no extraction field -> defaults to frame_index_seek_v1.
    legacy = json.loads(corrected)
    legacy.pop("extraction_algorithm")
    (output / EVIDENCE_MANIFEST).write_bytes(json.dumps(legacy, indent=2).encode())
    assert _manifest(output).extraction_algorithm == "frame_index_seek_v1"           # still readable
    tc.extract_tracklet_crops(mid, jid, store=store)
    reuse = json.loads((output / tc.RUN_METRICS).read_bytes())["reuse"]
    assert reuse["manifest_reused"] is False
    assert (output / EVIDENCE_MANIFEST).read_bytes() == corrected                      # rebuilt from v2 checkpoints
    # Seek-era checkpoints live under a different fingerprint and cannot be reused.
    sources = _manifest(output).sources
    policy = _manifest(output).policy
    current = tc.evidence_fingerprint(sources, policy)
    old_version = tc.CROP_SCHEMA_VERSION
    try:
        tc.CROP_SCHEMA_VERSION = "1.0.0"
        assert tc.evidence_fingerprint(sources, policy) != current
    finally:
        tc.CROP_SCHEMA_VERSION = old_version


def test_j_corrected_evidence_invalidates_dependent_memory_and_runs(job, monkeypatch):
    """Operational path: memory and a reconciliation run built on seek-era evidence become stale when the
    corrected manifest is published; nothing old is reported CURRENT."""
    from identity_job_workers import prepare_generation_fixture
    from src.identity import ReconciliationConfig, ShadowReconciliationService
    from src.identity.player_memory import PlayerIdentityMemory, refresh_player_memory

    store, mid, jid, output = job
    rows = pd.read_parquet(output / "stage_9_final.parquet")
    rows = rows[rows.track_id != 5].reset_index(drop=True)  # memory build needs every frame decodable
    rows.to_parquet(output / "stage_9_final.parquet")
    keep = pd.read_parquet(output / "stage_2b_embeddings.parquet")
    keep = keep[keep.det_idx != 5].reset_index(drop=True)
    keep.to_parquet(output / "stage_2b_embeddings.parquet")
    prepare_generation_fixture(store, mid, jid, output)
    monkeypatch.setattr("src.identity.reference_index._get_swin6_runtime", lambda *_: pytest.fail("no Swin6"))
    tc.extract_tracklet_crops(mid, jid, store=store)
    legacy = json.loads((output / EVIDENCE_MANIFEST).read_bytes())
    legacy.pop("extraction_algorithm")
    data = json.dumps(legacy, indent=2).encode()
    (output / EVIDENCE_MANIFEST).write_bytes(data)                                     # state before 4.1 ...
    from src.identity.contact_sheets import write_contact_sheets
    write_contact_sheets(output, EvidenceManifest.model_validate_json(data), hashlib.sha256(data).hexdigest())  # ... incl. its contact sheets
    assert refresh_player_memory(store, mid, jid)["memory_health"] == "READY"
    svc = ShadowReconciliationService(mid, store=store)
    old_run = svc.generate_tracklet_candidates(jid, config=ReconciliationConfig(reconciliation_mode="RETROSPECTIVE"))
    old_id = old_run["manifest"]["reconciliation_run_id"]
    tc.extract_tracklet_crops(mid, jid, store=store)                                   # corrected evidence published
    assert PlayerIdentityMemory(mid, store=store).get_memory_summary()["memory_health"] == "STALE"
    assert refresh_player_memory(store, mid, jid)["memory_health"] == "READY"
    old_status = svc.get_reconciliation_status(jid, run_id=old_id)
    assert old_status["run_health"] == "STALE_EVIDENCE_MANIFEST"  # root cause reported; never CURRENT
    assert old_status["staleness_status"] != "CURRENT"
    new_run = svc.generate_tracklet_candidates(jid, config=ReconciliationConfig(reconciliation_mode="RETROSPECTIVE"))
    assert new_run["manifest"]["reconciliation_run_id"] != old_id
    assert svc._run_dir(old_id).is_dir()                                               # history kept


def test_j_completed_generation_job_from_the_previous_extractor_is_not_reused(job, monkeypatch):
    """A generation job completed by the seek-era extractor must not satisfy a new submission (no 200 reuse)."""
    from src.identity import generation_jobs as gj

    store, mid, jid, _ = job
    config = gj.IdentityGenerationConfig(job_id=jid)
    current_key, provenance = gj.submission_fingerprint(store, mid, jid, config)
    assert provenance["evidence_extraction"] == {"algorithm": "sequential_decode_v2", "crop_schema": "1.1.0",
                                                 "media_clock": "1.0.0"}  # Phase 4.2 adds the clock schema
    monkeypatch.setattr(tc, "CROP_SCHEMA_VERSION", "1.0.0")
    monkeypatch.setattr("src.identity.evidence_contracts.CURRENT_EXTRACTION_ALGORITHM", "frame_index_seek_v1")
    seek_era_key, _ = gj.submission_fingerprint(store, mid, jid, config)
    assert seek_era_key != current_key  # different job identity -> a new execution, never REUSED_COMPLETED

"""
Phase 4.2 — D20: one authoritative media clock and genuine-gap short-window eligibility.

A CFR index on a real MP4        B VFR index (controlled decoder; no ffmpeg/PyAV here — the real VFR proof is
C shared clock in reconciliation   the daytime match, audit §21)
D 18 s genuine reappearance      E exact 30 s boundary inclusive, one frame above excluded
F synthetic tail + synthetic query head cannot qualify a genuine gap > 30 s
G full-extent overlap still excluded   H CAUSAL: no future observations    I invalid timestamps explicit
J index bound to source / scope / checksum   K evidence capture times == clock   L deterministic index
M memory / runs invalidated, algorithm 2.4.0   (N background jobs: tests/test_identity_generation_jobs.py and
tests/test_reconciliation_jobs.py exercise the same workers, which now build the index)
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import src.identity.media_clock as mc
from src.identity import ReconciliationConfig, ShadowReconciliationService
from src.identity.player_memory import PlayerIdentityMemory, refresh_player_memory
from src.identity.reconciliation import RECONCILIATION_ALGORITHM_VERSION
from test_canonical_player_mapping import _setup_prompt08_workspace
from test_evidence_frame_alignment import _build

FPS = 30.0


class FakeCapture:
    """Decoder double returning controlled presentation times (ms) for a fixed number of frames."""

    def __init__(self, times_ms):
        self.times, self.i = list(times_ms), -1

    def isOpened(self):
        return True

    def getBackendName(self):
        return "TEST_DOUBLE"

    def read(self):
        if self.i + 1 >= len(self.times):
            return False, None
        self.i += 1
        return True, np.zeros((2, 2, 3), np.uint8)

    def get(self, _prop):
        return self.times[self.i]

    def release(self):
        pass


def _patch_decoder(monkeypatch, times_ms):
    monkeypatch.setattr(mc.cv2, "VideoCapture", lambda *_a, **_k: FakeCapture(times_ms))


def _vfr_times(n, fps=FPS):
    """Strictly increasing, non-uniform presentation times deviating up to 0.5 s from k/fps."""
    return [round((k / fps + 0.5 * math.sin(k / 200.0)) * 1000.0, 3) for k in range(n)]


# ---------------------------------------------------------------------------
# A / L / B / I / J / K — the index
# ---------------------------------------------------------------------------
def test_a_l_cfr_index_on_a_real_video_is_exact_and_deterministic(tmp_path):
    store, mid, jid, output = _build(tmp_path)
    index = mc.build_media_timestamp_index(store, mid, jid)
    assert index["status"] == mc.VERIFIED and index["classification"] == "CONSTANT_FRAME_RATE"
    assert index["frame_count"] == 100 and index["decoder"]["frame_numbering"] == "sequential_read_from_0"
    clock = mc.resolve_media_clock(store, mid, jid)
    assert clock.verified and clock.index_sha256 == index["content_sha256"]
    for k in (0, 1, 37, 99):
        assert clock.seconds(k) == pytest.approx(k / 25.0, abs=1e-6)
        assert clock.frame_at_or_before(k / 25.0) == k
    assert math.isnan(clock.seconds(100))                        # beyond the decoded stream: no extrapolation
    first = (output / mc.MEDIA_TIMESTAMPS).read_bytes()
    mc.build_media_timestamp_index(store, mid, jid)
    assert (output / mc.MEDIA_TIMESTAMPS).read_bytes() == first   # L


def test_b_vfr_index_uses_decoder_times_not_nominal_fps(tmp_path, monkeypatch):
    store, mid, jid, _ = _build(tmp_path)
    times = [0.0, 40.0, 65.0, 115.0, 140.0] + [140.0 + 33.0 * i for i in range(1, 96)]
    _patch_decoder(monkeypatch, times)
    index = mc.build_media_timestamp_index(store, mid, jid)
    assert index["status"] == mc.VERIFIED and index["classification"] == "VARIABLE_FRAME_RATE"
    clock = mc.resolve_media_clock(store, mid, jid)
    assert clock.seconds(3) == pytest.approx(0.115) and clock.seconds(3) != pytest.approx(3 / 25.0)
    assert clock.frame_at_or_before(0.064) == 1 and clock.frame_at_or_before(0.065) == 2
    assert index["validation"]["interval_ms"]["min"] == 25.0 and index["validation"]["interval_ms"]["max"] == 50.0


@pytest.mark.parametrize("times,reason", [
    ([0.0, float("nan")] + [33.0 * i for i in range(2, 100)], "NON_FINITE_TIMESTAMPS"),
    ([0.0, 40.0, 30.0] + [33.0 * i for i in range(3, 100)], "BACKWARD_TIMESTAMPS"),
    ([0.0, 40.0, 40.0] + [40.0 + 33.0 * i for i in range(1, 98)], "REPEATED_TIMESTAMPS"),
    ([33.0 * i for i in range(99)], "FRAME_COUNT_MISMATCH"),
    ([], "VIDEO_NOT_DECODABLE"),
])
def test_i_invalid_timestamps_are_explicit_and_never_published(tmp_path, monkeypatch, times, reason):
    store, mid, jid, output = _build(tmp_path)
    _patch_decoder(monkeypatch, times)
    index = mc.build_media_timestamp_index(store, mid, jid)
    assert index["status"] == mc.INSUFFICIENT and reason in index["validation"]["reasons"]
    assert not (output / mc.MEDIA_TIMESTAMPS).exists()
    clock = mc.ensure_media_timestamp_index(store, mid, jid)
    assert clock.status == mc.NOMINAL and reason in clock.reason


def test_j_index_is_bound_to_source_scope_and_checksum(tmp_path):
    store, mid, jid, output = _build(tmp_path)
    mc.build_media_timestamp_index(store, mid, jid)
    path = output / mc.MEDIA_TIMESTAMPS
    good = path.read_bytes()
    tampered = json.loads(good)
    tampered["timestamps_ms"][5] += 1.0
    path.write_bytes(json.dumps(tampered).encode())
    assert mc.resolve_media_clock(store, mid, jid).reason == "INDEX_CHECKSUM_MISMATCH"
    other = json.loads(good)
    other["job_id"] = "job_other"
    body = {k: v for k, v in other.items() if k != "content_sha256"}
    other["content_sha256"] = __import__("hashlib").sha256(mc._canonical(body)).hexdigest()
    path.write_bytes(mc._canonical(other))
    assert mc.resolve_media_clock(store, mid, jid).reason == "INDEX_SCOPE_MISMATCH"
    path.write_bytes(good)
    assert mc.resolve_media_clock(store, mid, jid).verified
    with store.get_match_video_abs_path(mid).open("ab") as stream:
        stream.write(b"replaced")  # a different video file at the same path
    clock = mc.resolve_media_clock(store, mid, jid)
    assert clock.status == mc.NOMINAL and clock.reason == "INDEX_SOURCE_MISMATCH"


def test_k_evidence_capture_times_match_the_clock(tmp_path):
    import src.identity.tracklet_crops as tc
    from src.identity.evidence_contracts import EVIDENCE_MANIFEST, EvidenceManifest

    store, mid, jid, output = _build(tmp_path)
    tc.extract_tracklet_crops(mid, jid, store=store)
    mc.build_media_timestamp_index(store, mid, jid)
    evidence = EvidenceManifest.model_validate_json((output / EVIDENCE_MANIFEST).read_bytes())
    samples = sum(len(t.samples) for t in evidence.tracklets)
    assert mc.evidence_timestamp_mismatches(evidence, mc.resolve_media_clock(store, mid, jid)) == {
        "checked": samples, "mismatched": 0}


# ---------------------------------------------------------------------------
# C–H, M — reconciliation semantics on one clock
# ---------------------------------------------------------------------------
def _trk(track_id, seconds, synthetic_seconds=()):
    return {"track_id": track_id,
            "samples": [{"frame_id": int(round(t * FPS)), "timestamp_seconds": t, "weights": {0: 1.0}} for t in seconds],
            "synthetic_frames": [int(round(t * FPS)) for t in synthetic_seconds]}


SPECS = [
    _trk(1, [0.0, 2.0, 5.0]),                                  # target, genuine end 5 s
    _trk(2, [23.0, 24.0]),                                     # D: genuine gap 18 s
    _trk(3, [35.0, 36.0]),                                     # E: genuine gap exactly 30.0 s (inclusive)
    _trk(4, [35.0 + 1 / FPS, 37.0]),                           # E: one frame above 30 s
    _trk(5, [38.0, 39.0, 40.0], synthetic_seconds=[42.0, 45.0]),   # F target: synthetic tail to 45 s
    _trk(6, [70.5, 71.0], synthetic_seconds=[69.5]),           # F query: synthetic head 69.5 s, genuine 70.5 s
    _trk(7, [80.0, 82.0], synthetic_seconds=[84.0]),           # G target: synthetic tail to 84 s
    _trk(8, [83.0, 85.0]),                                     # G query: genuine start inside the tail
]


@pytest.fixture()
def wsc(tmp_path, monkeypatch):
    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, fps=FPS, track_specs=SPECS)
    assert refresh_player_memory(ws["store"], ws["match_id"], ws["job_id"])["memory_health"] == "READY"
    return ws


def _run(ws, mode="RETROSPECTIVE", **kw):
    return ShadowReconciliationService(ws["match_id"], store=ws["store"]).generate_tracklet_candidates(
        ws["job_id"], config=ReconciliationConfig(reconciliation_mode=mode, **kw))


def _pair(run, src, dst):
    return [c for c in run["candidates"] if c["source_tracklet_id"] == f"trk_{src:04d}"
            and c.get("target_tracklet_id") == f"trk_{dst:04d}"]


def test_d_e_f_g_genuine_window_boundary_synthetic_and_overlap(wsc):
    run = _run(wsc)
    manifest = run["manifest"]
    assert manifest["reconciliation_algorithm_version"] == RECONCILIATION_ALGORITHM_VERSION == "2.4.0"
    assert manifest["short_window_gap_basis"] == "GENUINE_OBSERVATION"
    assert manifest["media_clock"]["status"] == mc.NOMINAL  # fixture video is not decodable -> explicit flag
    d = _pair(run, 2, 1)
    assert len(d) == 1 and d[0]["temporal_gap_seconds"] == pytest.approx(18.0)            # D
    assert d[0]["genuine_temporal_gap_seconds"] == pytest.approx(18.0)
    e = _pair(run, 3, 1)
    assert len(e) == 1 and e[0]["genuine_temporal_gap_seconds"] == pytest.approx(30.0)    # E inclusive
    assert _pair(run, 4, 1) == []                                                          # E one frame above
    # F: full-extent gap 69.5 - 45 = 24.5 s (<= 30) but genuine gap 70.5 - 40 = 30.5 s (> 30) -> not eligible.
    assert _pair(run, 6, 5) == []
    # G: the target's synthetic tail (to 84 s) overlaps the query's genuine start (83 s) -> full-extent conflict.
    assert _pair(run, 8, 7) == []
    assert any(x["source_tracklet_id"] == "trk_0008" and x["target_id"] == "trk_0007"
               and x["exclusion_reason"] == "TEMPORAL_OVERLAP_CONFLICT" for x in run["exclusions"])
    for c in run["candidates"]:
        if c.get("genuine_temporal_gap_seconds") is not None:
            assert c["genuine_temporal_gap_seconds"] <= 30.0 + 1e-9


def test_h_causal_replay_uses_no_future_observations(wsc):
    first_genuine = {f"trk_{s['track_id']:04d}": min(x["timestamp_seconds"] for x in s["samples"]) for s in SPECS}
    run = _run(wsc, mode="CAUSAL")
    assert run["candidates"]
    for c in run["candidates"]:
        if c.get("source_gallery_type") == "RECENT_ROLLING_MEMORY":
            assert c["target_last_evidence_timestamp"] <= first_genuine[c["source_tracklet_id"]] + 1e-9
            assert c["target_last_genuine_observation_timestamp"] <= first_genuine[c["source_tracklet_id"]] + 1e-9


def test_c_m_shared_vfr_clock_invalidates_and_drives_every_time(wsc, monkeypatch):
    store, mid, jid = wsc["store"], wsc["match_id"], wsc["job_id"]
    old = _run(wsc)
    svc = ShadowReconciliationService(mid, store=store)
    frames = int(store.get_video_metadata(mid).frame_count)
    _patch_decoder(monkeypatch, _vfr_times(frames))
    clock = mc.ensure_media_timestamp_index(store, mid, jid)
    monkeypatch.undo()
    assert clock.verified and clock.classification == "VARIABLE_FRAME_RATE"
    # M: the published index is a memory input -> memory stale, old run not current.
    assert PlayerIdentityMemory(mid, store=store).get_memory_summary()["memory_health"] == "STALE"
    assert refresh_player_memory(store, mid, jid)["memory_health"] == "READY"
    old_status = svc.get_reconciliation_status(jid, run_id=old["manifest"]["reconciliation_run_id"])
    assert old_status["staleness_status"] != "CURRENT"
    new = _run(wsc)
    assert new["manifest"]["reconciliation_run_id"] != old["manifest"]["reconciliation_run_id"]
    assert new["manifest"]["media_clock"]["status"] == mc.VERIFIED
    assert new["manifest"]["media_clock"]["index_sha256"] == clock.index_sha256
    # C: memory replay, spans, retention and gaps all read the same clock.
    replay = PlayerIdentityMemory(mid, store=store)._ready()["replay_samples"]
    for sample in replay:
        assert sample["timestamp_seconds"] == pytest.approx(clock.seconds(sample["frame_id"]), abs=1e-9)
        assert sample["media_clock_status"] == mc.VERIFIED and "capture_timestamp_seconds" in sample
    d = _pair(new, 2, 1)
    expected = clock.seconds(int(23.0 * FPS)) - clock.seconds(int(5.0 * FPS))
    assert len(d) == 1 and d[0]["temporal_gap_seconds"] == pytest.approx(expected, abs=1e-6)
    assert d[0]["genuine_temporal_gap_seconds"] == pytest.approx(expected, abs=1e-6)
    assert abs(expected - 18.0) > 0.05  # the clock, not frame/fps, decided the gap
    assert d[0]["target_last_genuine_observation_timestamp"] == pytest.approx(clock.seconds(int(5.0 * FPS)))

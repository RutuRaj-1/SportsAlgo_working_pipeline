"""D21: rendering an annotated video must not invalidate identity memory, reconciliation or the video itself.

Before D21 the annotated-video route registered the MP4 in ``pipeline_manifest.json`` and identity memory hashed that
file raw, so every render made memory STALE -> recovery changed the memory revision -> a new reconciliation run ->
the freshly rendered video read as outdated -> re-render repeated the cycle. Identity code now fingerprints the
manifest semantically (``pipeline_manifest_identity_v1``): render bookkeeping is excluded, everything else still
invalidates. Temporary stores only. The renderer is replaced by a tiny real MP4 writer so the route's publication
path (metadata, manifest registration, freshness) runs for real without decoding a video.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.identity import player_memory as pm
from src.identity import generation_jobs as gj
from src.identity.dependency_fingerprints import (PIPELINE_MANIFEST_DEPENDENCY_KEY, PIPELINE_MANIFEST_SEMANTIC_SCHEMA,
                                                  pipeline_manifest_identity_digest)
from src.identity.evidence_access import output_directory
from src.identity.evidence_provenance import artifact_hash
from src.identity.identity_transactions import (IdentityEventSubmission, identity_projection_status,
                                                submit_identity_event)
from src.identity.reconciliation import ReconciliationConfig, ShadowReconciliationService
from src.storage import LocalStorageService, reset_local_store_cache
from tests.test_overlay_memory_snapshot import _workspace

RENDER = "src.exp_det_track.render_overlay.render"


def _fake_render(calls=None, before_write=None):
    def render(*, exp_id, video_path, out_path, scale=1.0, identity_overlay=None, **_):
        if calls is not None:
            calls.append(identity_overlay.get("identity_mapping_revision"))
        if before_write is not None:
            before_write()
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (64, 48))
        for i in range(3):
            writer.write(np.full((48, 64, 3), 40 * i, np.uint8))
        writer.release()
    return render


def _client():
    from src.server import app
    return TestClient(app)


def _render(client, mid, jid):
    response = client.post(f"/api/matches/{mid}/jobs/{jid}/annotated-video", json={"force": True})
    assert response.status_code == 200, response.text
    return response.json()["annotated_video"]


def _video(client, mid, jid):
    return client.get(f"/api/matches/{mid}/jobs/{jid}/manifest").json()["annotated_video"]


def _memory(st, mid):
    summary = pm.PlayerIdentityMemory(mid, store=st).get_memory_summary()
    return summary["memory_health"], summary.get("memory_revision")


def _run(st, mid, jid):
    status = ShadowReconciliationService(mid, store=st).get_reconciliation_status(jid)
    return status["run_health"], status["reconciliation_run_id"]


def _pipeline_manifest(st, mid, jid) -> Path:
    return st.get_job_output_dir(mid, jid) / "pipeline_manifest.json"


def _refresh(st, mid, jid):
    return pm.PlayerIdentityMemory(mid, store=st).refresh_from_review_history(jid)


# ---------------------------------------------------------------------------------------------------------------
# A-D, K, L: render twice, restart; nothing identity-derived moves; the video stays current
# ---------------------------------------------------------------------------------------------------------------
def test_rendering_does_not_invalidate_memory_reconciliation_or_video(tmp_path, monkeypatch):
    st, mid, jid = _workspace(tmp_path, monkeypatch)
    monkeypatch.setattr(RENDER, _fake_render())
    client = _client()
    memory0, run0 = _memory(st, mid), _run(st, mid, jid)
    assert memory0[0] == "READY" and run0[0] == "HEALTHY"
    manifest_bytes0 = _pipeline_manifest(st, mid, jid).read_bytes()

    first = _render(client, mid, jid)
    manifest_bytes1 = _pipeline_manifest(st, mid, jid).read_bytes()
    assert manifest_bytes1 != manifest_bytes0                                 # the MP4 really was registered
    assert any(a.get("artifact_type") == "annotated_video" for a in json.loads(manifest_bytes1)["artifacts"])
    assert _memory(st, mid) == memory0                                        # A: same READY revision
    assert _run(st, mid, jid) == run0                                         # C: run still HEALTHY and current
    assert identity_projection_status(st, mid)["status"] == "CONSISTENT"      # D
    assert first["is_outdated"] is False

    second = _render(client, mid, jid)
    assert _pipeline_manifest(st, mid, jid).read_bytes() != manifest_bytes0
    assert _memory(st, mid) == memory0 and _run(st, mid, jid) == run0         # B: consecutive renders
    assert second["is_outdated"] is False and _video(client, mid, jid)["is_outdated"] is False
    provenance = second["render_provenance"]
    assert provenance["provenance_schema"] == "annotated_overlay_provenance_v1"
    assert provenance["dependency_schema"] == PIPELINE_MANIFEST_DEPENDENCY_KEY
    assert provenance["reconciliation_memory_revision"] == memory0[1]
    out = st.get_job_output_dir(mid, jid)
    assert provenance["output_sha256"] == artifact_hash(out / "annotated_overlay.mp4")
    assert provenance["canonical_revision"] and provenance["overlay_map_sha256"]

    # K: restart (fresh store, fresh services, fresh client) after rendering.
    reset_local_store_cache()
    st2 = LocalStorageService(st.root)
    assert _memory(st2, mid) == memory0 and _run(st2, mid, jid) == run0
    assert identity_projection_status(st2, mid)["status"] == "CONSISTENT"
    assert _video(_client(), mid, jid)["is_outdated"] is False
    # L: the Phase 7A snapshot check still sees a consistent, unchanged memory.
    from src.identity import resolve_overlay_identity_map
    snap = resolve_overlay_identity_map(mid, jid, store=st2)["memory_snapshot"]
    assert snap["status"] == "CONSISTENT" and snap["end_check"] == "UNCHANGED"


def test_negative_control_raw_manifest_hash_reproduces_render_staleness(tmp_path, monkeypatch):
    """Old dependency behaviour (raw byte hash of pipeline_manifest.json): one render makes memory STALE."""
    st, mid, jid = _workspace(tmp_path, monkeypatch)
    monkeypatch.setattr(pm, "pipeline_manifest_identity_digest", artifact_hash)
    assert _refresh(st, mid, jid)["memory_health"] == "READY"
    monkeypatch.setattr(RENDER, _fake_render())
    _render(_client(), mid, jid)
    assert _memory(st, mid)[0] == "STALE"
    assert identity_projection_status(st, mid)["status"] == "RECOVERY_REQUIRED"
    assert _refresh(st, mid, jid)["refresh"]["reason"] == "SOURCE_INPUTS_CHANGED:jobs"


# ---------------------------------------------------------------------------------------------------------------
# E, F: genuine source / identity inputs still invalidate; only render bookkeeping is excluded
# ---------------------------------------------------------------------------------------------------------------
def test_semantic_digest_contract():
    base = {"schema_version": "1.0.0", "match_id": "m", "job_id": "j", "source_video_sha256": "a" * 64,
            "reid_sha256": "b" * 64,
            "artifacts": [{"artifact_type": "parquet_stage", "stage": "stage_9", "relative_path": "stage_9_final.parquet",
                           "sha256": "c" * 64}]}
    video = {"artifact_type": "annotated_video", "stage": "render_overlay", "relative_path": "annotated_overlay.mp4",
             "sha256": "d" * 64, "size_bytes": 10}

    def digest(tmp, data, raw=None):
        path = tmp / "pipeline_manifest.json"
        path.write_bytes(raw if raw is not None else json.dumps(data).encode())
        return pipeline_manifest_identity_digest(path)

    tmp = Path(pytest.importorskip("tempfile").mkdtemp())
    try:
        ref = digest(tmp, base)
        assert ref.startswith(PIPELINE_MANIFEST_SEMANTIC_SCHEMA + ":")
        assert digest(tmp, base) == ref                                                    # deterministic
        assert digest(tmp, None, raw=json.dumps(base, indent=2).encode()) == ref           # formatting only
        assert digest(tmp, {**base, "artifacts": base["artifacts"] + [video]}) == ref      # render registered
        assert digest(tmp, {**base, "artifacts": base["artifacts"] + [{**video, "sha256": "e" * 64}]}) == ref
        # Everything else is identity-relevant (conservative), including entries/fields the contract does not know.
        assert digest(tmp, {**base, "source_video_sha256": "f" * 64}) != ref
        assert digest(tmp, {**base, "reid_sha256": "f" * 64}) != ref
        assert digest(tmp, {**base, "artifacts": [{**base["artifacts"][0], "sha256": "f" * 64}]}) != ref
        assert digest(tmp, {**base, "note": "new field"}) != ref
        assert digest(tmp, {**base, "artifacts": base["artifacts"] + [{**video, "stage": "stage_9"}]}) != ref
        assert digest(tmp, {**base, "artifacts": base["artifacts"] + [{**video, "artifact_type": "support_artifact"}]}) != ref
        unparseable = digest(tmp, None, raw=b"{not json")
        assert unparseable.startswith("raw:") and digest(tmp, None, raw=b"{not json!") != unparseable
        assert digest(tmp, None, raw=b"[]").startswith("raw:")
        (tmp / "pipeline_manifest.json").unlink()
        assert pipeline_manifest_identity_digest(tmp / "pipeline_manifest.json") is None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_genuine_inputs_still_invalidate_memory_and_generation_reuse(tmp_path, monkeypatch):
    st, mid, jid = _workspace(tmp_path, monkeypatch)
    path = _pipeline_manifest(st, mid, jid)
    original = path.read_bytes()
    config = gj.IdentityGenerationConfig(job_id=jid)
    fingerprint0 = gj.submission_fingerprint(st, mid, jid, config)[0]

    data = json.loads(original)
    data["artifacts"].append({"artifact_type": "annotated_video", "stage": "render_overlay",
                              "relative_path": "annotated_overlay.mp4", "sha256": "d" * 64, "size_bytes": 1})
    path.write_text(json.dumps(data, indent=2))
    assert _memory(st, mid)[0] == "READY"                                   # render bookkeeping only
    assert gj.submission_fingerprint(st, mid, jid, config)[0] == fingerprint0

    for mutate in (lambda d: d.update(reid_sha256="e" * 64),               # feature-space provenance
                   lambda d: d.update(source_video_sha256="e" * 64),       # source video provenance
                   lambda d: [a.update(sha256="e" * 64) for a in d["artifacts"]
                              if a.get("relative_path") == "stage_9_final.parquet"]):   # Stage 9 checksum
        changed = json.loads(original)
        mutate(changed)
        path.write_text(json.dumps(changed))
        assert _memory(st, mid)[0] == "STALE"
        assert gj.submission_fingerprint(st, mid, jid, config)[0] != fingerprint0
    path.write_bytes(original)
    assert _memory(st, mid)[0] == "READY"

    # E: the source video itself changes.
    video = st.get_match_video_abs_path(mid)
    source = video.read_bytes()
    video.write_bytes(source + b"changed")
    assert _memory(st, mid)[0] == "STALE"
    assert gj.submission_fingerprint(st, mid, jid, config)[0] != fingerprint0
    video.write_bytes(source)
    # F: Stage 9 and evidence inputs.
    stage9 = st.get_job_output_dir(mid, jid) / "stage_9_final.parquet"
    stage9_bytes = stage9.read_bytes()
    stage9.write_bytes(stage9_bytes + b"\x00")
    assert _memory(st, mid)[0] == "STALE"
    stage9.write_bytes(stage9_bytes)
    from src.identity.evidence_contracts import EVIDENCE_MANIFEST
    evidence = st.get_job_output_dir(mid, jid) / EVIDENCE_MANIFEST
    evidence_bytes = evidence.read_bytes()
    evidence.write_bytes(evidence_bytes + b" ")
    assert _memory(st, mid)[0] == "STALE"
    evidence.write_bytes(evidence_bytes)
    assert _memory(st, mid)[0] == "READY"


# ---------------------------------------------------------------------------------------------------------------
# G, H, I: identity changes still outdate the video; failures and concurrent changes never fake currency
# ---------------------------------------------------------------------------------------------------------------
def _link(st, mid, jid, key):
    code, _ = submit_identity_event(mid, IdentityEventSubmission(
        event_type="link_tracklets", job_id=jid, idempotency_key=key, reviewer="QA",
        subject={"source_track_id": 104}, object={"source_track_id": 218}), store=st)
    assert code == 201


def test_identity_event_outdates_rendered_video(tmp_path, monkeypatch):
    st, mid, jid = _workspace(tmp_path, monkeypatch)
    monkeypatch.setattr(RENDER, _fake_render())
    client = _client()
    assert _render(client, mid, jid)["is_outdated"] is False
    _link(st, mid, jid, "d21-event-after-render")
    info = _video(client, mid, jid)
    assert info["is_outdated"] is True and "Canonical identity mapping changed" in info["outdated_reason"]
    assert _render(client, mid, jid)["is_outdated"] is False                      # a fresh render is current again


def test_interrupted_render_leaves_identity_state_untouched(tmp_path, monkeypatch):
    st, mid, jid = _workspace(tmp_path, monkeypatch)

    def crash(**_):
        raise RuntimeError("encoder died")

    monkeypatch.setattr(RENDER, crash)
    manifest_bytes = _pipeline_manifest(st, mid, jid).read_bytes()
    memory0, run0 = _memory(st, mid), _run(st, mid, jid)
    response = _client().post(f"/api/matches/{mid}/jobs/{jid}/annotated-video", json={"force": True})
    assert response.status_code == 500
    out = st.get_job_output_dir(mid, jid)
    assert _pipeline_manifest(st, mid, jid).read_bytes() == manifest_bytes
    assert not (out / "annotated_overlay_meta.json").exists() and not (out / "annotated_overlay.mp4").exists()
    assert _memory(st, mid) == memory0 and _run(st, mid, jid) == run0
    assert identity_projection_status(st, mid)["status"] == "CONSISTENT"


def test_identity_change_during_render_cannot_produce_a_current_video(tmp_path, monkeypatch):
    st, mid, jid = _workspace(tmp_path, monkeypatch)
    used = []
    monkeypatch.setattr(RENDER, _fake_render(used, before_write=lambda: _link(st, mid, jid, "d21-event-mid-render")))
    client = _client()
    rendered = _render(client, mid, jid)
    assert rendered["identity_mapping_revision"] == used[0]            # provenance = the inputs actually rendered
    assert rendered["is_outdated"] is True
    assert rendered["current_identity_mapping_revision"] != used[0]


# ---------------------------------------------------------------------------------------------------------------
# J: historical (pre-D21) memory projections migrate explicitly and deterministically
# ---------------------------------------------------------------------------------------------------------------
def _publish_legacy_memory(st, mid, jid, monkeypatch):
    real_state = pm.PlayerIdentityMemory._state

    def legacy_state(self):
        roster, assets, revision = real_state(self)
        jobs = {}
        for job, entry in revision["jobs"].items():
            entry = dict(entry)
            entry.pop(PIPELINE_MANIFEST_DEPENDENCY_KEY)
            entry["pipeline_manifest.json"] = artifact_hash(output_directory(self.store, self.match_id, job)
                                                            / "pipeline_manifest.json")
            jobs[job] = entry
        return roster, assets, {**revision, "jobs": jobs}

    with monkeypatch.context() as patch:
        patch.setattr(pm.PlayerIdentityMemory, "_state", legacy_state)
        legacy = pm.PlayerIdentityMemory(mid, store=st).rebuild_from_review_history(jid)
        assert legacy["memory_health"] == "READY"
    return legacy["memory_revision"]


def test_legacy_dependency_schema_migrates_once_and_deterministically(tmp_path, monkeypatch):
    st, mid, jid = _workspace(tmp_path, monkeypatch)
    svc = ShadowReconciliationService(mid, store=st)
    before = svc.get_reconciliation_candidates(jid, limit=1000)["candidates"]
    legacy_revision = _publish_legacy_memory(st, mid, jid, monkeypatch)
    # The old raw-hash fingerprint is never read as the semantic one: the legacy projection is not READY.
    assert _memory(st, mid) == ("STALE", legacy_revision)
    copy_root = tmp_path / "copy"
    shutil.copytree(st.root, copy_root)

    migrated = _refresh(st, mid, jid)
    assert migrated["memory_health"] == "READY"
    assert migrated["refresh"]["refresh_path"] == "FULL_REBUILD"
    assert migrated["refresh"]["reason"] == "DEPENDENCY_SCHEMA_MIGRATION:" + PIPELINE_MANIFEST_DEPENDENCY_KEY
    assert migrated["memory_revision"] != legacy_revision
    again = _refresh(st, mid, jid)
    assert again["refresh"]["refresh_path"] == "UNCHANGED" and again["memory_revision"] == migrated["memory_revision"]

    # Deterministic: migrating an identical copy yields the identical revision.
    copy_store = LocalStorageService(copy_root)
    assert _refresh(copy_store, mid, jid)["memory_revision"] == migrated["memory_revision"]

    # The migration does not recur on renders, and reconciliation semantics are unchanged.
    monkeypatch.setattr(RENDER, _fake_render())
    svc.generate_tracklet_candidates(jid, config=ReconciliationConfig(reconciliation_mode="RETROSPECTIVE"))
    _render(_client(), mid, jid)
    assert _memory(st, mid) == ("READY", migrated["memory_revision"])
    after = svc.get_reconciliation_candidates(jid, limit=1000)["candidates"]

    def semantic(rows):
        drop = ("reconciliation_run_id", "candidate_id", "memory_revision", "created_at", "decision_state_revision")
        return [{k: v for k, v in row.items() if k not in drop} for row in rows]

    assert semantic(after) == semantic(before)

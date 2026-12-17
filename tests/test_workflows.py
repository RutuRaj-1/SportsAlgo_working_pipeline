"""Phase 8B: automated workflows, proposal / raw / canonical video outputs and D21 consistency (temporary stores).

Children run in-process through the real worker entry point (``generation_worker.run_job``); the fixture video is a
placeholder, so frame rendering is replaced by a small real MP4 writer with the expected frame count (every other step
-- overlay maps, encoding, verification, publication, provenance, freshness -- is the production code).
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.identity import generation_jobs as gj
from src.identity import video_outputs as vo
from src.identity import workflows as wf
from src.identity.generation_worker import run_job
from src.identity.grouping import GroupingConfig, GroupingProposalService

FROZEN_CONSERVATIVE = "fdd8e567bf9f11cd4023be53e8bab6ae3b00624257ae8b55d179310bdd095aed"
PORTS = wf.WorkflowPorts(enqueue_identity=None)   # children are created, then executed explicitly below


@pytest.fixture
def ws(tmp_path, monkeypatch):
    from tests.test_overlay_memory_snapshot import _workspace

    st, mid, jid = _workspace(tmp_path, monkeypatch)

    def tiny_render(out_dir, video, target, scale, overlay):
        frames = st.get_video_metadata(mid).frame_count
        writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
        for i in range(frames):
            writer.write(np.full((48, 64, 3), i % 255, np.uint8))
        writer.release()

    monkeypatch.setattr(vo, "_render_frames", tiny_render)
    return st, mid, jid


def _request(jid, **kw):
    body = {"source_job_id": jid, "grouping_profile": "EXPLORATORY",
            "render": {"enabled": True, "include_audio": False}, **kw}
    return wf.WorkflowRequest.model_validate(body)


def _drive(st, mid, wid, ports=PORTS, max_rounds=20):
    """Run every pending child of this workflow in-process and advance until terminal (no sleeps)."""
    for _ in range(max_rounds):
        record = wf.advance(st, mid, wid, ports=ports)
        if record["status"] != "RUNNING":
            return record
        for child in record["children"]:
            if child["kind"] in ("identity_generation", "reconciliation", "grouping_proposals", "video_render"):
                if gj.read_job(st, mid, child["job_id"]).status in gj.ACTIVE:
                    run_job(st.root, mid, child["job_id"])
    return wf.read_workflow(st, mid, wid)


def _job_ids(st, mid):
    root = gj.jobs_root(st, mid)
    return sorted(p.name for p in root.iterdir()) if root.is_dir() else []


def _sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _identity_snapshot(st, mid, jid):
    from src.identity.player_memory import PlayerIdentityMemory

    summary = PlayerIdentityMemory(mid, store=st).get_memory_summary()
    out = st.get_job_output_dir(mid, jid)
    return {"audit": _sha(st.safe_resolve(Path("matches") / mid / "reviews" / "audit_history.jsonl")),
            "memory": (summary["memory_health"], summary["memory_revision"]),
            "pipeline_manifest": _sha(out / "pipeline_manifest.json"),
            "generation_fingerprint": gj.submission_fingerprint(st, mid, jid, gj.IdentityGenerationConfig(job_id=jid))[0],
            "canonical_dir": sorted(p.name for p in (st.root / "matches" / mid / "identity_canonical").glob("*"))}


# ---------------------------------------------------------------------------------------------------------------
# Profiles and preflight
# ---------------------------------------------------------------------------------------------------------------
def test_profile_contract_propagates_explicitly_and_keeps_legacy_fingerprints():
    legacy = wf.WorkflowRequest(source_job_id="job_x", grouping_profile="CONSERVATIVE")
    assert legacy.grouping_job_request("r").config().fingerprint() == FROZEN_CONSERVATIVE   # default = baseline
    multicue = wf.WorkflowRequest(source_job_id="job_x", processing_profile="EXPERIMENTAL_MULTICUE")
    historical = wf.WorkflowRequest(source_job_id="job_x", processing_profile="EXPERIMENTAL_MULTICUE_HISTORICAL",
                                    historical_retrieval={"horizon_seconds": 120})
    assisted = wf.WorkflowRequest(source_job_id="job_x", processing_profile="ASSISTED_IDENTITY_PROCESSING")
    raw = wf.WorkflowRequest(source_job_id="job_x", processing_profile="RAW_TRACKING")
    assert multicue.grouping_job_request("r").cue_profile == "MULTICUE_EXPERIMENTAL_V1"
    assert multicue.grouping_job_request("r").historical_retrieval is None
    h = historical.grouping_job_request("r")
    assert h.historical_retrieval.enabled and h.historical_retrieval.horizon_seconds == 120
    assert assisted.grouping_job_request("r").mode == "ASSISTED" and legacy.grouping_job_request("r").mode == "UNASSISTED"
    assert "GROUPING_RUNNING" not in wf.stage_plan(raw) and wf.stage_plan(raw)[-2:] == ["PREVIEW_RENDERING", "COMPLETED"]
    prints = {r.fingerprint()[0] for r in (legacy, multicue, historical, assisted, raw)}
    assert len(prints) == 5                                   # every profile is distinguishable in provenance


def test_preflight_reports_missing_models_and_incompatible_jobs(ws, monkeypatch):
    st, mid, jid = ws
    import src.pipeline.model_registry as mr

    def missing(_):
        raise FileNotFoundError("Detector checkpoint missing")
    monkeypatch.setattr(mr, "resolve_verified_detector", missing)
    fresh = wf.preflight(st, mid, wf.WorkflowRequest())                   # no source job: fresh CV needed
    assert fresh["status"] == "BLOCKED" and "MISSING_MODEL" in fresh["blocking_codes"]
    monkeypatch.setattr(mr, "resolve_verified_detector", lambda p: {"relative_path": "yolov8m.pt", "sha256": "x"})
    sub = wf.preflight(st, mid, wf.WorkflowRequest())
    assert "DETECTOR_SUBSTITUTION_REQUIRES_EXPLICIT_CHOICE" in sub["blocking_codes"]   # never silent substitution
    explicit = wf.preflight(st, mid, wf.WorkflowRequest(cv={"detector_model_path": "yolov8m.pt"}))
    assert "DETECTOR_SUBSTITUTION_REQUIRES_EXPLICIT_CHOICE" not in explicit["blocking_codes"]
    with pytest.raises(wf.WorkflowPreflightError):
        wf.submit_workflow(st, mid, wf.WorkflowRequest(), ports=PORTS)
    downstream = wf.preflight(st, mid, _request(jid))                     # completed CV job: no model needed
    assert downstream["status"] == "READY" and not downstream["needs_fresh_cv"]
    with pytest.raises(Exception):
        wf.submit_workflow(st, mid, _request("job_not_in_this_match"), ports=PORTS)


# ---------------------------------------------------------------------------------------------------------------
# End-to-end chaining, reuse, D21, no authoritative events
# ---------------------------------------------------------------------------------------------------------------
def test_workflow_chains_reuses_and_publishes_a_proposal_video_without_identity_events(ws):
    st, mid, jid = ws
    before = _identity_snapshot(st, mid, jid)
    code, body = wf.submit_workflow(st, mid, _request(jid), ports=PORTS)
    assert code == 202 and body["outcome"] == "CREATED" and body["status"] == "RUNNING"
    record = _drive(st, mid, body["workflow_id"])
    assert record["status"] == "COMPLETED", record["failure"]
    stages = record["stages"]
    assert stages["EVIDENCE_RUNNING"]["outcome"] == "REUSED_EXISTING_EVIDENCE"        # no regeneration
    assert stages["MEMORY_RUNNING"]["outcome"] == "REUSED_READY_MEMORY"
    assert stages["RECONCILIATION_RUNNING"]["status"] == "COMPLETED"
    assert [c["kind"] for c in record["children"]] == ["reconciliation", "grouping_proposals", "video_render"]
    out = record["outputs"]
    assert out["proposal_run_id"].startswith("gpr_") and out["render_id"].startswith("rv_") and out["video_mode"] == "PROPOSED"
    assert record["review_readiness"]["status"] == "READY_FOR_OPTIONAL_REVIEW"
    assert record["review_readiness"]["identity_verification"] == "NOT_REVIEWED"
    videos = vo.list_outputs(st, mid, jid)
    assert [(v["mode"], v["freshness"]["status"], v["integrity_status"]) for v in videos] == [("PROPOSED", "CURRENT", "VERIFIED")]
    assert videos[0]["output"]["codec"] in ("h264", "mp4v") and videos[0]["output"]["frame_count"] == 3600
    assert wf.status_view(st, record)["outputs_freshness"] == "CURRENT"
    assert _identity_snapshot(st, mid, jid) == before        # no events, memory/D21/generation fingerprint unchanged
    # Completed-workflow reuse: identical submission returns the same workflow without new child jobs.
    jobs = _job_ids(st, mid)
    t0 = time.perf_counter()
    code2, again = wf.submit_workflow(st, mid, _request(jid), ports=PORTS)
    assert code2 == 200 and again["outcome"] == "REUSED_COMPLETED" and again["workflow_id"] == body["workflow_id"]
    assert _job_ids(st, mid) == jobs and time.perf_counter() - t0 < 30


def test_duplicate_submissions_and_crash_between_child_creation_and_stage_publication(ws, monkeypatch):
    st, mid, jid = ws
    _, first = wf.submit_workflow(st, mid, _request(jid), ports=PORTS)
    _, dup = wf.submit_workflow(st, mid, _request(jid), ports=PORTS)
    assert dup["outcome"] == "DEDUPLICATED" and dup["workflow_id"] == first["workflow_id"]
    record = wf.read_workflow(st, mid, first["workflow_id"])
    stage = record["stage"]
    child = record["stages"][stage]["child_job_id"]
    assert child and gj.read_job(st, mid, child).status in gj.ACTIVE
    jobs = _job_ids(st, mid)
    # Crash: the child exists but the stage record never persisted its ID.
    record["stages"][stage]["child_job_id"] = None
    record["children"] = []
    wf._write(st, record)
    again = wf.advance(st, mid, first["workflow_id"], ports=PORTS)
    assert again["stages"][stage]["child_job_id"] == child and _job_ids(st, mid) == jobs   # re-adopted, not duplicated
    assert again["stages"][stage]["child_submission_outcome"] == "DEDUPLICATED"
    # Negative control: with non-deterministic child job IDs the same crash would create a second active child.
    import uuid
    import src.identity.reconciliation_jobs as rj
    monkeypatch.setattr(rj, "_fingerprint", lambda *a, **k: uuid.uuid4().hex * 2)
    again["stages"][stage]["child_job_id"] = None
    wf._write(st, again)
    wf.advance(st, mid, first["workflow_id"], ports=PORTS)
    assert len(_job_ids(st, mid)) == len(jobs) + 1


def test_downstream_failure_is_recoverable_without_rerunning_earlier_stages(ws, monkeypatch):
    st, mid, jid = ws

    def broken(*a, **k):
        raise RuntimeError("encoder crashed")
    real = vo._render_frames
    monkeypatch.setattr(vo, "_render_frames", broken)
    _, body = wf.submit_workflow(st, mid, _request(jid), ports=PORTS)
    record = _drive(st, mid, body["workflow_id"])
    assert record["status"] == "FAILED" and record["failure"]["stage"] == "PREVIEW_RENDERING"
    assert record["failure"]["code"] == "RENDERING_FAILED" and record["failure"]["retry_eligible"]
    proposal = record["outputs"]["proposal_run_id"]
    assert GroupingProposalService(mid, store=st).load_run(proposal)        # grouping result preserved
    earlier = {c["stage"]: c["job_id"] for c in record["children"] if c["stage"] != "PREVIEW_RENDERING"}
    monkeypatch.setattr(vo, "_render_frames", real)
    retried = wf.retry_workflow(st, mid, body["workflow_id"], ports=PORTS)
    assert retried["attempts"] == 2
    record = _drive(st, mid, body["workflow_id"])
    assert record["status"] == "COMPLETED" and record["outputs"]["proposal_run_id"] == proposal
    # Dependency change: the published proposal run disappears -> outputs STALE -> a new execution reuses what is valid.
    import shutil
    shutil.move(str(st.root / "matches" / mid / "identity_proposals" / "runs" / proposal), str(st.root.parent / proposal))
    assert wf.status_view(st, record)["outputs_freshness"] == "STALE"
    _, again = wf.submit_workflow(st, mid, _request(jid), ports=PORTS)
    assert again["outcome"] == "CREATED" and again["workflow_id"].startswith(body["workflow_id"] + "_")
    rerun = _drive(st, mid, again["workflow_id"])
    assert rerun["status"] == "COMPLETED" and rerun["outputs"]["proposal_run_id"] == proposal     # deterministic
    by_stage = rerun["stages"]
    assert by_stage["RECONCILIATION_RUNNING"]["child_submission_outcome"] == "REUSED_COMPLETED"   # not re-run
    assert {c["stage"]: c["job_id"] for c in record["children"] if c["stage"] != "PREVIEW_RENDERING"} == earlier
    assert sum(1 for c in record["children"] if c["kind"] == "grouping_proposals") == 1   # no rerun of grouping


def test_restart_recovery_and_runner_resume_without_blocking_worker_slots(ws):
    st, mid, jid = ws
    t0 = time.perf_counter()
    _, body = wf.submit_workflow(st, mid, _request(jid), ports=PORTS)
    assert time.perf_counter() - t0 < 30 and body["status"] == "RUNNING"   # returned while its child is QUEUED
    child = wf.read_workflow(st, mid, body["workflow_id"])["stages"]["RECONCILIATION_RUNNING"]["child_job_id"]
    assert gj.read_job(st, mid, child).status.value == "queued"            # orchestrator holds no worker slot
    from src.storage import LocalStorageService, reset_local_store_cache
    reset_local_store_cache()
    restarted = LocalStorageService(st.root)                               # "restart": fresh store, fresh runner
    assert (mid, body["workflow_id"]) in wf.active_workflows(restarted)
    runner = wf.WorkflowRunner(ports=PORTS)
    for _ in range(10):
        for c in wf.read_workflow(restarted, mid, body["workflow_id"])["children"]:
            if gj.read_job(restarted, mid, c["job_id"]).status in gj.ACTIVE:
                run_job(restarted.root, mid, c["job_id"])
        runner.tick()
        if wf.read_workflow(restarted, mid, body["workflow_id"])["status"] != "RUNNING":
            break
    final = wf.read_workflow(restarted, mid, body["workflow_id"])
    assert final["status"] == "COMPLETED" and sum(1 for c in final["children"] if c["kind"] == "reconciliation") == 1


def test_stale_dependencies_are_never_published_as_current(ws, monkeypatch):
    st, mid, jid = ws
    calls = {"n": 0}
    real = GroupingProposalService.freshness

    def stale_once(self, run_id, manifest=None):
        calls["n"] += 1
        if calls["n"] <= 1:
            return {"status": "STALE", "changed_dependencies": ["stage_9_sha256"]}
        return real(self, run_id, manifest)

    monkeypatch.setattr(GroupingProposalService, "freshness", stale_once)
    _, body = wf.submit_workflow(st, mid, _request(jid, render={"enabled": False}), ports=PORTS)
    record = _drive(st, mid, body["workflow_id"])
    assert record["status"] == "COMPLETED" and record["stale_recoveries"] == 1   # re-derived instead of publishing
    monkeypatch.setattr(GroupingProposalService, "freshness",
                        lambda self, run_id, manifest=None: {"status": "STALE", "changed_dependencies": ["x"]})
    with pytest.raises(Exception, match="STALE_DEPENDENCY"):
        vo.submit(st, mid, jid, vo.RenderRequest(mode="PROPOSED", proposal_run_id=record["outputs"]["proposal_run_id"]))
    _, other = wf.submit_workflow(st, mid, _request(jid, render={"enabled": False}, idempotency_key="always-stale-01"),
                                  ports=PORTS)
    final = _drive(st, mid, other["workflow_id"])
    assert final["status"] == "RECOVERY_REQUIRED" and final["failure"]["code"] == "STALE_DEPENDENCIES"


def test_extended_grouping_never_publishes_a_degraded_run_when_evidence_is_unavailable(ws):
    st, mid, jid = ws
    video = st.get_match_video_abs_path(mid)
    request = _request(jid, processing_profile="EXPERIMENTAL_MULTICUE_HISTORICAL", render={"enabled": False})
    _, body = wf.submit_workflow(st, mid, request, ports=PORTS)
    runs_dir = st.root / "matches" / mid / "identity_proposals" / "runs"
    for _ in range(10):                                       # run until reconciliation is done and grouping queued
        record = wf.advance(st, mid, body["workflow_id"], ports=PORTS)
        if record["stage"] == "GROUPING_RUNNING":
            break
        for child in record["children"]:
            if gj.read_job(st, mid, child["job_id"]).status in gj.ACTIVE:
                run_job(st.root, mid, child["job_id"])
    assert record["stage"] == "GROUPING_RUNNING"
    hidden = video.with_name(video.name + ".hidden")
    video.rename(hidden)                                      # the source video disappears while grouping runs
    try:
        record = _drive(st, mid, body["workflow_id"])
    finally:
        hidden.rename(video)
    assert record["status"] == "FAILED" and record["failure"]["stage"] == "GROUPING_RUNNING"
    assert record["failure"]["code"] == "GROUPING_FAILED" and "EVIDENCE_" in record["failure"]["message"]
    assert not runs_dir.is_dir() or not any(runs_dir.iterdir())          # nothing degraded was published
    wf.retry_workflow(st, mid, body["workflow_id"], ports=PORTS)
    record = _drive(st, mid, body["workflow_id"])
    assert record["status"] == "COMPLETED"
    content = GroupingProposalService(mid, store=st).load_run(record["outputs"]["proposal_run_id"])["content"]
    assert content["multicue"]["evidence_problem"] is None and content["multicue"]["evidence_tracklets_with_features"] > 0
    assert content["multicue"]["historical"]["enabled"] and content["config"]["historical"]["enabled"]


def test_cancellation_stops_orchestration_and_can_be_retried(ws):
    st, mid, jid = ws
    _, body = wf.submit_workflow(st, mid, _request(jid), ports=PORTS)
    cancelled = wf.cancel_workflow(st, mid, body["workflow_id"])
    assert cancelled["status"] == "CANCELLED" and cancelled["failure"]["code"] == "CANCELLED"
    assert wf.advance(st, mid, body["workflow_id"], ports=PORTS)["status"] == "CANCELLED"
    wf.retry_workflow(st, mid, body["workflow_id"], ports=PORTS)
    assert _drive(st, mid, body["workflow_id"])["status"] == "COMPLETED"


# ---------------------------------------------------------------------------------------------------------------
# Proposal overlay and three isolated video modes
# ---------------------------------------------------------------------------------------------------------------
def _open_run(st, mid, jid):
    cfg = GroupingConfig(profile="CUSTOM", min_similarity=0.5, min_margin=0.0, abstain_on_reconciliation_ambiguity=False)
    return GroupingProposalService(mid, store=st).generate(jid, mode="UNASSISTED", config=cfg)["proposal_run_id"]


def test_proposal_overlay_labels_are_run_scoped_and_never_canonical(ws):
    from src.exp_det_track.render_overlay import identity_box_color, identity_label_lines

    st, mid, jid = ws
    run_id = _open_run(st, mid, jid)
    overlay = vo.resolve_proposal_overlay_map(st, mid, jid, run_id)
    content = GroupingProposalService(mid, store=st).load_run(run_id)["content"]
    assert overlay["mapping_mode"] == "PROPOSED" and overlay["proposal_run_id"] == run_id and not overlay["authoritative"]
    statuses = {v["status"] for v in overlay["tracks"].values()}
    assert "VERIFIED" not in statuses and "PROVISIONAL" not in statuses
    for group in content["groups"]:
        labels = {overlay["tracks"][str(m["source_track_id"])]["proposal_label"] for m in group["members"]}
        assert labels == {group["proposal_label"]}                  # one G-label for every member of a group
        first = overlay["tracks"][str(group["members"][0]["source_track_id"])]
        text, info = identity_label_lines(first, group["members"][0]["source_track_id"], 0.9, "original")
        assert text.startswith(group["proposal_label"] + " | ") and "MACHINE PROPOSAL" in info and "P" not in text.split("|")[0][:1]
        colours = {identity_box_color(overlay["tracks"][str(m["source_track_id"])], True, m["source_track_id"])
                   for m in group["members"]}
        assert len(colours) == 1
    for u in content["unresolved"]:
        assert overlay["tracks"][u["tracklet_id"].split("_")[1].lstrip("0")]["status"] == "UNKNOWN"
    other = vo.resolve_proposal_overlay_map(st, mid, jid, GroupingProposalService(mid, store=st).generate(
        jid, mode="UNASSISTED", config=GroupingConfig.for_profile("CONSERVATIVE"))["proposal_run_id"])
    assert other["identity_mapping_revision"] != overlay["identity_mapping_revision"]   # labels belong to their run


def test_raw_proposed_and_canonical_outputs_are_isolated_and_keep_d21(ws):
    st, mid, jid = ws
    run_id = _open_run(st, mid, jid)
    before = _identity_snapshot(st, mid, jid)
    legacy_overlay = st.get_job_output_dir(mid, jid) / "annotated_overlay.mp4"
    legacy_before = _sha(legacy_overlay)
    results = {}
    for mode in ("RAW", "PROPOSED", "CANONICAL"):
        req = vo.RenderRequest(mode=mode, proposal_run_id=run_id if mode == "PROPOSED" else None, include_audio=False)
        results[mode] = vo.render_video(st, mid, jid, req)
        assert GroupingProposalService(mid, store=st).freshness(run_id)["status"] == "CURRENT"
    ids = {m: r["render_id"] for m, r in results.items()}
    assert len(set(ids.values())) == 3
    listed = {v["mode"]: v for v in vo.list_outputs(st, mid, jid)}
    assert set(listed) == {"RAW", "PROPOSED", "CANONICAL"} and all(v["freshness"]["status"] == "CURRENT" for v in listed.values())
    assert results["PROPOSED"]["provenance"]["dependencies"]["proposal_run_id"] == run_id
    assert "proposal_run_id" not in results["CANONICAL"]["provenance"]["dependencies"]
    assert results["CANONICAL"]["provenance"]["dependencies"].get("identity_mapping_revision")
    assert _identity_snapshot(st, mid, jid) == before                # D21: manifest, memory, generation fingerprint
    assert _sha(legacy_overlay) == legacy_before                     # the legacy canonical output is not overwritten
    assert vo.render_video(st, mid, jid, vo.RenderRequest(mode="RAW", include_audio=False))["idempotent_reuse"]
    # An authoritative identity change makes the CANONICAL output stale but leaves RAW current.
    from src.identity.identity_transactions import IdentityEventSubmission, submit_identity_event
    submit_identity_event(mid, IdentityEventSubmission(event_type="link_tracklets", job_id=jid,
                                                       idempotency_key="workflow-d21-01", reviewer="QA",
                                                       subject={"source_track_id": 104}, object={"source_track_id": 218}),
                          store=st)
    fresh = {v["mode"]: v["freshness"]["status"] for v in vo.list_outputs(st, mid, jid)}
    assert fresh["CANONICAL"] == "STALE" and fresh["RAW"] == "CURRENT"


def test_render_publication_is_atomic_and_media_access_is_scoped(ws, monkeypatch):
    st, mid, jid = ws

    def fails_after_writing(out_dir, video, target, scale, overlay):
        Path(target).write_bytes(b"partial")
        raise RuntimeError("killed mid-render")

    monkeypatch.setattr(vo, "_render_frames", fails_after_writing)
    with pytest.raises(RuntimeError):
        vo.render_video(st, mid, jid, vo.RenderRequest(mode="RAW", include_audio=False))
    root = st.root / "matches" / mid / "video_outputs" / jid
    assert not any(root.glob("rv_*")) and not any(root.glob(".tmp_*")) and vo.list_outputs(st, mid, jid) == []
    for bad in ("../../etc", "rv_../x", "not_a_render"):
        with pytest.raises(Exception):
            vo.video_path(st, mid, jid, bad)


def test_killed_render_staging_is_swept_and_concurrent_renders_are_refused(ws, monkeypatch):
    from src.identity.identity_lock import identity_lock_path
    from src.storage.process_lock import interprocess_lock

    st, mid, jid = ws
    req = vo.RenderRequest(mode="RAW", include_audio=False)
    render_id = vo.render_id_of(vo.overlay_for_mode(st, mid, jid, req)[1])
    root = st.root / "matches" / mid / "video_outputs" / jid
    abandoned = root / f".tmp_{render_id}_deadbeef"                 # left by a worker killed mid-render
    abandoned.mkdir(parents=True)
    (abandoned / "render_mp4v.mp4").write_bytes(b"x" * 1024)
    other = root / ".tmp_rv_other_render_0000"                       # another render's staging is never touched
    other.mkdir()
    import threading
    holding, release = threading.Event(), threading.Event()

    def other_renderer():                                           # the lock is reentrant per thread, so hold it elsewhere
        with interprocess_lock(identity_lock_path(st, mid, f"render_staging_{render_id}"), timeout=5.0, label="test"):
            holding.set()
            release.wait(30)

    worker = threading.Thread(target=other_renderer)
    worker.start()
    assert holding.wait(10)
    try:
        with pytest.raises(Exception, match="RENDER_IN_PROGRESS"):
            vo.render_video(st, mid, jid, req)                       # a live renderer is never swept or duplicated
    finally:
        release.set()
        worker.join()
    assert abandoned.is_dir()
    result = vo.render_video(st, mid, jid, req)
    assert not abandoned.exists() and other.is_dir()
    assert result["provenance"]["metrics"]["abandoned_staging_removed"] == 1
    assert [p.name for p in root.glob(".tmp_*")] == [other.name]
    late = root / f".tmp_{render_id}_after_publication"                 # killed between publication and cleanup
    late.mkdir()
    assert vo.render_video(st, mid, jid, req)["idempotent_reuse"] and not late.exists()
    _, created = vo.submit(st, mid, jid, req)                           # the job-level reuse path sweeps as well
    run_job(st.root, mid, created["render_job_id"])
    late.mkdir()
    _, reused = vo.submit(st, mid, jid, req)
    assert reused["outcome"] == "REUSED_COMPLETED" and not late.exists()


def test_workflow_api_routes_are_read_only_and_scoped(ws):
    from fastapi.testclient import TestClient
    from src.server import app
    from tests.test_identity_grouping import _files

    st, mid, jid = ws
    client = TestClient(app)
    assert client.post(f"/api/matches/{mid}/workflows", json={"source_job_id": "job_unknown"}).status_code == 404
    assert client.post(f"/api/matches/{mid}/workflows", json={"processing_profile": "MAGIC"}).status_code == 422
    _, body = wf.submit_workflow(st, mid, _request(jid), ports=PORTS)
    _drive(st, mid, body["workflow_id"])
    snapshot = _files(st.root)
    listing = client.get(f"/api/matches/{mid}/workflows").json()["workflows"]
    detail = client.get(f"/api/matches/{mid}/workflows/{body['workflow_id']}").json()
    pre = client.get(f"/api/matches/{mid}/workflows/preflight", params={"source_job_id": jid}).json()
    videos = client.get(f"/api/matches/{mid}/jobs/{jid}/videos").json()["videos"]
    one = client.get(f"/api/matches/{mid}/jobs/{jid}/videos/{videos[0]['render_id']}").json()
    assert _files(st.root) == snapshot                              # GETs are side-effect free
    assert listing[0]["workflow_id"] == body["workflow_id"] and detail["status"] == "COMPLETED"
    assert pre["status"] == "READY" and one["freshness"]["status"] == "CURRENT"
    download = client.get(videos[0]["download_url"])
    assert download.status_code == 200 and download.headers["content-type"] == "video/mp4"
    assert client.get(f"/api/matches/{mid}/jobs/{jid}/videos/rv_missing0000000000000/download").status_code == 404
    assert client.get(f"/api/matches/{mid}/jobs/{jid}/videos/..%2F..%2Fsecret/download").status_code in (400, 404, 422)


# ---------------------------------------------------------------------------------------------------------------
# Bounded historical enumeration at long-video scale
# ---------------------------------------------------------------------------------------------------------------
def test_historical_enumeration_and_comparisons_stay_bounded_at_scale(monkeypatch):
    import src.identity.reconciliation as rec
    from src.identity.multicue import HistoricalRetrievalConfig, historical_candidates

    calls = {"n": 0}

    def count(q, t, **k):
        calls["n"] += 1
        return None

    monkeypatch.setattr(rec, "compare_tracklet_evidence", count)
    n = 3000                                                     # ~90-minute match density
    spans = {f"t{i:05d}": (i * 1.8, i * 1.8 + 1.0) for i in range(n)}
    samples = {t: [({"timestamp_seconds": s[0], "checkpoint_sha256": "ck"}, None)] for t, s in spans.items()}
    cfg = HistoricalRetrievalConfig(enabled=True, horizon_seconds=300, max_targets_per_query=60)
    t0 = time.perf_counter()
    out = historical_candidates(samples, spans, cfg)
    elapsed = time.perf_counter() - t0
    assert out["stats"]["comparisons"] == calls["n"] <= out["stats"]["queries"] * 60
    assert out["enumerated_targets"] <= out["stats"]["queries"] * 62          # never a scan of every tracklet
    assert out["stats"]["capped_queries"] > 0 and elapsed < 20

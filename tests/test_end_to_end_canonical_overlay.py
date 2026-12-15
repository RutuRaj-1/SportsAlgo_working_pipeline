"""
End-to-End Persistent Canonical Identity, Annotated Video & API Contract Tests:
- Part 8 job-scoped REST contracts (/identity/summary, /canonical-players, /tracklet-associations, /unassigned-tracklets, /reconciliation/run, /player/{id}/reappearances)
- Render annotated_overlay.mp4 with VERIFIED canonical ID + Stage 9 tracklet ID + reappearance badge vs CANDIDATE UNVERIFIED vs UNKNOWN
- annotated_overlay_meta.json outdated detection after human review changes and reset after regeneration
- Job isolation (new job does not inherit old job tracklet associations)
- Restart recovery (fresh LocalStorageService reload preserves associations, memory & overlay sync)
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.exp_det_track.render_overlay import _canonical_color, render as render_overlay
from src.identity import resolve_overlay_identity_map
from src.storage import LocalStorageService, reset_local_store_cache
from tests.test_diagnostic_fixes import _setup_job_store


def _read_video_frame_count(mp4_path: Path) -> int:
    cap = cv2.VideoCapture(str(mp4_path))
    assert cap.isOpened()
    cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return cnt


def test_part8_contracts_and_job_isolation_and_restart_recovery(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from src.server import app

    ws = _setup_job_store(
        tmp_path,
        monkeypatch,
        with_tracklets_index=True,
        with_evidence=True,
        with_roster_player=True,
    )
    mid, jid = ws["match_id"], ws["job_id"]
    pid = ws["player"]["player"]["player_id"]
    client = TestClient(app)

    # Generate identity + memory cleanly via API
    gen = client.post(f"/api/matches/{mid}/identity/generate", json={"job_id": jid, "extract_crops": True, "sync": True})
    assert gen.status_code == 200, gen.text

    # Run RETROSPECTIVE reconciliation via alias route
    rec = client.post(
        f"/api/matches/{mid}/jobs/{jid}/identity/reconciliation/run",
        json={"reconciliation_mode": "RETROSPECTIVE", "force_rebuild": True, "sync": True},
    )
    assert rec.status_code == 200, rec.text
    run_id = rec.json()["manifest"]["reconciliation_run_id"]

    # Fetch run detail endpoint
    run_det = client.get(f"/api/matches/{mid}/jobs/{jid}/identity/reconciliation/runs/{run_id}")
    assert run_det.status_code == 200
    assert run_det.json()["reconciliation_run_id"] == run_id

    # Assign both tracklets 101 and 102 to the SAME canonical player
    for tid in (101, 102):
        r_rev = client.post(
            f"/api/matches/{mid}/reviews",
            json={"track_id": tid, "job_id": jid, "action": "manual_assign", "assigned_player_id": pid, "reviewer": "Coach"},
        )
        assert r_rev.status_code == 200, r_rev.text

    # Summary endpoint metrics
    sum_resp = client.get(f"/api/matches/{mid}/identity/summary?job_id={jid}")
    assert sum_resp.status_code == 200
    s = sum_resp.json()
    assert s["total_stage9_tracklets"] == 2
    assert s["human_verified_canonical_identities"] == 1
    assert s["verified_mapped_tracklets"] == 2
    assert s["unassigned_tracklets"] == 0
    assert s["multi_tracklet_players_count"] == 1
    assert s["reappearance_associations_count"] == 1
    assert s["reconciliation_run_id"] == run_id

    # Job-scoped canonical-players, tracklet-associations, unassigned-tracklets, player detail & reappearances
    cp = client.get(f"/api/matches/{mid}/jobs/{jid}/identity/canonical-players").json()
    assert cp["canonical_state"] == "READY"
    assert cp["players"][0]["associated_original_track_ids"] == [101, 102]

    assoc = client.get(f"/api/matches/{mid}/jobs/{jid}/identity/tracklet-associations").json()
    assert assoc["total"] == 2
    assert {a["canonical_player_id"] for a in assoc["associations"]} == {pid}

    unass = client.get(f"/api/matches/{mid}/jobs/{jid}/identity/unassigned-tracklets").json()
    assert unass["total"] == 0

    plr_det = client.get(f"/api/matches/{mid}/jobs/{jid}/identity/player/{pid}").json()
    assert plr_det["player"]["player_id"] == pid
    assert len(plr_det["review_history"]) >= 2

    reapp = client.get(f"/api/matches/{mid}/jobs/{jid}/identity/player/{pid}/reappearances").json()
    assert len(reapp["reappearances"]) == 1
    assert reapp["reappearances"][0]["from_track_id"] == 101
    assert reapp["reappearances"][0]["to_track_id"] == 102

    # Simulated backend restart: reset singleton cache and verify persistence from disk
    reset_local_store_cache()
    assoc_after = client.get(f"/api/matches/{mid}/jobs/{jid}/identity/tracklet-associations").json()
    assert assoc_after["total"] == 2
    assert {a["canonical_player_id"] for a in assoc_after["associations"]} == {pid}

    # New job in the same match must NOT inherit prior job's tracklet associations!
    store2 = LocalStorageService(ws["store"].root)
    from src.storage.schemas import JobStatus

    job2 = store2.create_job(
        mid,
        pipeline_id="deep_eiou_swin6",
        pipeline_name="Deep-EIoU + Swin6",
        configuration={},
        job_type="cv_pipeline",
        status=JobStatus.COMPLETED,
        current_stage="Completed",
    )
    cp2 = client.get(f"/api/matches/{mid}/jobs/{job2.job_id}/identity/canonical-players").json()
    assert cp2["initialized"] is False
    assert cp2["summary"]["verified_mapped_tracklets"] == 0


def test_annotated_video_canonical_rendering_and_staleness_cycle(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from src.server import app

    ws = _setup_job_store(
        tmp_path,
        monkeypatch,
        with_tracklets_index=True,
        with_evidence=True,
        with_roster_player=True,
    )
    mid, jid = ws["match_id"], ws["job_id"]
    pid = ws["player"]["player"]["player_id"]
    client = TestClient(app)

    # Render BEFORE any human verification (only UNKNOWN / UNASSIGNED)
    r1 = client.post(f"/api/matches/{mid}/jobs/{jid}/annotated-video", json={"force": True})
    assert r1.status_code == 200, r1.text
    v1 = r1.json()["annotated_video"]
    assert v1["available"] is True
    assert v1["is_outdated"] is False
    assert v1["verified_tracklets_count"] == 0
    rev1 = v1["identity_mapping_revision"]

    out_dir = ws["store"].get_job_output_dir(mid, jid)
    assert (out_dir / "annotated_overlay_meta.json").is_file()
    assert _read_video_frame_count(out_dir / "annotated_overlay.mp4") >= 8

    # Now verify Tracklets 101 and 102 under the SAME canonical player
    for tid in (101, 102):
        assert client.post(
            f"/api/matches/{mid}/reviews",
            json={"track_id": tid, "job_id": jid, "action": "manual_assign", "assigned_player_id": pid, "reviewer": "Coach"},
        ).status_code == 200

    # Manifest/analysis endpoint must immediately flag the old annotated video as OUTDATED!
    an_stale = client.get(f"/api/matches/{mid}/analysis?job_id={jid}").json()
    assert an_stale["annotated_video"]["is_outdated"] is True
    assert an_stale["annotated_video"]["identity_mapping_revision"] == rev1
    assert an_stale["annotated_video"]["current_identity_mapping_revision"] != rev1
    assert an_stale["annotated_video"]["current_verified_tracklets_count"] == 2

    # Overlay resolver must map both tracklets consistently and mark 102 as REAPPEARANCE
    ov_map = resolve_overlay_identity_map(mid, jid, store=ws["store"])
    assert ov_map["tracks"]["101"]["status"] == "VERIFIED"
    assert ov_map["tracks"]["101"]["canonical_player_id"] == pid
    assert ov_map["tracks"]["102"]["status"] == "VERIFIED"
    assert ov_map["tracks"]["102"]["canonical_player_id"] == pid
    assert ov_map["tracks"]["102"]["is_reappearance"] is True
    assert _canonical_color(pid) == _canonical_color(ov_map["tracks"]["102"]["canonical_player_id"])

    # Regenerating without force STILL re-renders when outdated, clearing is_outdated!
    r2 = client.post(f"/api/matches/{mid}/jobs/{jid}/annotated-video", json={"force": False})
    assert r2.status_code == 200, r2.text
    assert r2.json()["generated"] is True
    v2 = r2.json()["annotated_video"]
    assert v2["is_outdated"] is False
    assert v2["verified_tracklets_count"] == 2
    assert v2["verified_players_count"] == 1
    assert v2["identity_mapping_revision"] == ov_map["identity_mapping_revision"]

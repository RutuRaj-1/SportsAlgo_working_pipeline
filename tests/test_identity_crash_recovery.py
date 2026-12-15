"""Phase 6 §18: process-level crash recovery of the event-first identity transaction (D5).

A child process runs the real submission and dies with ``os._exit`` (no cleanup) at each boundary:

A before the authoritative append              D after decisions, before the canonical projection
B during the append (half a record on disk)    E after the canonical projection, before identity memory
C after the durable append, before projections F after every projection, before the response

For each boundary the test checks whether the event was committed, whether the lag is detected, that the startup
recovery (or the explicit recovery for a torn tail) rebuilds every projection, that a retry reuses the original
event, and that the recovered state equals a deterministic replay of the log. Temporary stores only.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.identity import canonical_store as cs
from src.identity.contracts import allocate_canonical_identity_id
from src.identity.human_review import rebuild_decisions_from_audit, submit_identity_decision
from src.identity.identity_transactions import (
    IdentityEventSubmission,
    IdentityTransactionError,
    event_id_for,
    identity_projection_status,
    quarantine_torn_audit_tail,
    read_audit_log,
    submit_identity_event,
)
from src.identity.player_memory import PlayerIdentityMemory
from src.identity.rolling_memory import json_bytes
from src.storage import LocalStorageService, reset_local_store_cache

ROOT = Path(__file__).resolve().parents[1]
CRASH_EXIT = 23
BOUNDARIES = ["A_before_append", "B_during_append", "C_after_append_before_decisions",
              "D_after_decisions_before_canonical", "E_after_canonical_before_memory",
              "F_after_projections_before_response"]
EXPECTED_LAG = {
    "C_after_append_before_decisions": {"canonical", "memory"},
    "D_after_decisions_before_canonical": {"canonical", "memory"},
    "E_after_canonical_before_memory": {"memory"},
    "F_after_projections_before_response": set(),
}


def _workspace(tmp_path, monkeypatch):
    from tests.test_canonical_player_mapping import _setup_prompt08_workspace

    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, track_specs=[
        {"track_id": 104, "samples": [{"frame_id": 0, "timestamp_seconds": 0.0, "weights": {4: 1.0}},
                                      {"frame_id": 180, "timestamp_seconds": 6.0, "weights": {4: 1.0}}]},
        {"track_id": 218, "samples": [{"frame_id": 720, "timestamp_seconds": 24.0, "weights": {4: 0.99, 5: 0.1}},
                                      {"frame_id": 900, "timestamp_seconds": 30.0, "weights": {4: 0.99, 5: 0.1}}]},
    ])
    st, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    # Baseline: one committed decision, so every projection (decisions, canonical, memory) exists before the crash.
    base = submit_identity_decision(mid, job_id=jid, track_id=218, action="defer", reviewer="QA", store=st)
    assert base["projection_status"] == "CONSISTENT"
    assert PlayerIdentityMemory(mid, store=st)._load()[1] == "READY"
    return ws, st, mid, jid


def _run_child(tmp_path, store, boundary: str, kind: str, match_id: str, request: dict) -> int:
    req = tmp_path / f"crash_{kind}_{boundary}.json"
    req.write_text(json.dumps(request), encoding="utf-8")
    env = {**os.environ, "SPORTSALGO_DATA_ROOT": str(store.root), "PYTHONPATH": str(ROOT)}
    proc = subprocess.run([sys.executable, "-m", "tests.identity_crash_worker", boundary, kind, match_id, str(req)],
                          cwd=ROOT, env=env, capture_output=True, timeout=300)
    assert proc.returncode == CRASH_EXIT, proc.stderr.decode()[-3000:]
    return proc.returncode


def _restart(store: LocalStorageService):
    cs._EPHEMERAL.clear()
    cs._OBS_CACHE.clear()
    reset_local_store_cache()
    return cs.recover_identity_projections(LocalStorageService(store.root), repair=True)


def _assert_equals_deterministic_replay(st, mid):
    store = cs.CanonicalIdentityStore(mid, store=st)
    loaded = store.load()
    assert loaded["status"] == "READY"
    assert json.loads(json_bytes(store.compute())) == loaded["content"]
    assert rebuild_decisions_from_audit(mid, store=st)["status"] in ("CONSISTENT", "EMPTY")
    manifest, health = PlayerIdentityMemory(mid, store=st)._load()
    assert health == "READY"
    assert manifest["inputs"]["review"] == read_audit_log(st, mid)["sha256"]
    status = identity_projection_status(st, mid)
    assert status["status"] == "CONSISTENT", status
    return loaded["content"]


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_identity_event_crash_recovery(tmp_path, monkeypatch, boundary):
    ws, st, mid, jid = _workspace(tmp_path, monkeypatch)
    request = {"event_type": "link_tracklets", "job_id": jid, "idempotency_key": f"crash-{boundary}",
               "reviewer": "QA", "subject": {"source_track_id": 104}, "object": {"source_track_id": 218}}
    event_id = event_id_for(mid, request["idempotency_key"])
    _run_child(tmp_path, st, boundary, "event", mid, request)
    log = read_audit_log(st, mid)
    committed = boundary not in ("A_before_append", "B_during_append")
    ids = [r.get("event_id") or r.get("review_id") for r in log["rows"]]
    assert (event_id in ids) is committed

    if boundary == "A_before_append":
        assert log["status"] == "INTACT" and len(ids) == 1
        assert identity_projection_status(st, mid)["status"] == "CONSISTENT"
    elif boundary == "B_during_append":
        assert log["status"] == "TORN_FINAL_RECORD" and len(ids) == 1
        assert identity_projection_status(st, mid)["status"] == "AUTHORITATIVE_LOG_RECOVERY_REQUIRED"
        sub = IdentityEventSubmission.model_validate(request)
        with pytest.raises(IdentityTransactionError) as blocked:
            submit_identity_event(mid, sub, store=st)
        assert blocked.value.code == "AUTHORITATIVE_LOG_RECOVERY_REQUIRED"
        restart = _restart(st)                     # startup reports the torn log and never repairs it
        assert restart[0]["audit_log"]["status"] == "TORN_FINAL_RECORD"
        quarantine_torn_audit_tail(st, mid, expected_audit_sha256=log["sha256"], reviewer="Ops")
    else:
        status = identity_projection_status(st, mid)
        assert set(status["lagging_projections"]) == EXPECTED_LAG[boundary], status
        assert status["status"] == ("CONSISTENT" if not EXPECTED_LAG[boundary] else "RECOVERY_REQUIRED")
        restart = _restart(st)                     # startup recovery rebuilds every lagging projection
        assert restart[0]["audit_log"]["status"] == "INTACT"
        if "memory" in EXPECTED_LAG[boundary]:
            assert restart[0]["memory"]["status"] == "REFRESHED"
        assert identity_projection_status(st, mid)["status"] == "CONSISTENT"

    # The client retries with the same idempotency key: committed events are reused, never duplicated.
    code, body = submit_identity_event(mid, IdentityEventSubmission.model_validate(request), store=st)
    assert code == (200 if committed else 201) and body["event_id"] == event_id
    rows = read_audit_log(st, mid)["rows"]
    assert [r.get("event_id") for r in rows].count(event_id) == 1 and len(rows) == 2
    content = _assert_equals_deterministic_replay(st, mid)
    ident = content["identities"][0]
    assert ident["canonical_identity_id"] == allocate_canonical_identity_id(mid, event_id)
    assert [m["tracklet_id"] for m in ident["members"]] == ["trk_0104", "trk_0218"]


@pytest.mark.parametrize("boundary", ["C_after_append_before_decisions", "F_after_projections_before_response"])
def test_legacy_review_crash_recovery(tmp_path, monkeypatch, boundary):
    ws, st, mid, jid = _workspace(tmp_path, monkeypatch)
    pid = ws["p1"]["player_id"]
    request = {"job_id": jid, "track_id": 104, "action": "manual_assign", "player_id": pid, "reviewer": "QA",
               "idempotency_key": f"legacy-crash-{boundary}"}
    _run_child(tmp_path, st, boundary, "legacy", mid, request)
    rows = read_audit_log(st, mid)["rows"]
    assert len(rows) == 2 and rows[-1]["idempotency_key"] == request["idempotency_key"]   # committed
    review_id = rows[-1]["review_id"]
    record = st.safe_resolve(Path("matches") / mid / "reviews" / f"{review_id}.json")
    decisions = st.get_job_output_dir(mid, jid) / "identity" / "review_results" / "decisions.json"
    if boundary == "C_after_append_before_decisions":
        status = identity_projection_status(st, mid)
        assert status["status"] == "RECOVERY_REQUIRED"
        job_state = status["decisions"]["jobs"][jid]
        assert job_state["status"] == "DIVERGENT" and job_state["mirror_status"] == "LAGGING"
        assert job_state["missing_review_records"] == [review_id] and not record.exists()
        restart = _restart(st)
        assert jid in restart[0]["decisions"]["repaired_jobs"]
    assert record.exists()
    assert json.loads(decisions.read_text())["by_tracklet"]["trk_0104"]["review_id"] == review_id
    result = submit_identity_decision(mid, store=st, **request)
    assert result["idempotent_replay"] is True and result["review_id"] == review_id
    assert len(read_audit_log(st, mid)["rows"]) == 2
    content = _assert_equals_deterministic_replay(st, mid)
    assert content["tracklets"][jid][0]["state"] == "VERIFIED"   # trk_0104 bound to the roster player

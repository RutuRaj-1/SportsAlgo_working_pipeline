"""Phase 7A: one verified identity-memory snapshot per overlay/workspace mapping operation (temporary stores only)."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

from src.identity import resolve_overlay_identity_map
from src.identity import player_memory as pm
from src.identity.identity_transactions import IdentityEventSubmission, submit_identity_event
from src.identity.reconciliation import ReconciliationConfig, ShadowReconciliationService


def _workspace(tmp_path, monkeypatch):
    from tests.test_canonical_player_mapping import _setup_prompt08_workspace

    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, track_specs=[
        {"track_id": 104, "samples": [{"frame_id": 0, "timestamp_seconds": 0.0, "weights": {4: 1.0}},
                                      {"frame_id": 180, "timestamp_seconds": 6.0, "weights": {4: 1.0}}]},
        {"track_id": 218, "samples": [{"frame_id": 720, "timestamp_seconds": 24.0, "weights": {4: 0.99, 5: 0.1}},
                                      {"frame_id": 900, "timestamp_seconds": 30.0, "weights": {4: 0.99, 5: 0.1}}]},
        {"track_id": 250, "samples": [{"frame_id": 1200, "timestamp_seconds": 40.0, "weights": {4: 0.97}},
                                      {"frame_id": 1260, "timestamp_seconds": 42.0, "weights": {4: 0.97}}]},
    ])
    st, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    ShadowReconciliationService(mid, store=st).generate_tracklet_candidates(
        jid, config=ReconciliationConfig(reconciliation_mode="RETROSPECTIVE", force_rebuild=True))
    return st, mid, jid


def _count(monkeypatch):
    counts = {"verified": 0, "dependencies": 0}
    real_load, real_dep = pm.PlayerIdentityMemory._load_verified, pm.PlayerIdentityMemory._dependencies_current

    def load(self):
        counts["verified"] += 1
        return real_load(self)

    def dep(self, d):
        counts["dependencies"] += 1
        return real_dep(self, d)

    monkeypatch.setattr(pm.PlayerIdentityMemory, "_load_verified", load)
    monkeypatch.setattr(pm.PlayerIdentityMemory, "_dependencies_current", dep)
    return counts


def _semantic(overlay):
    return {k: v for k, v in overlay.items() if k != "memory_snapshot"}


def test_overlay_map_is_identical_with_one_verified_snapshot(tmp_path, monkeypatch):
    st, mid, jid = _workspace(tmp_path, monkeypatch)
    counts = _count(monkeypatch)
    fast = resolve_overlay_identity_map(mid, jid, store=st)
    snap = fast["memory_snapshot"]
    assert snap["status"] == "CONSISTENT" and snap["end_check"] == "UNCHANGED"
    assert snap["memory_verifications"] == 2 and snap["memory_reuses"] >= 1   # entry + exit, all reads reused
    assert counts["verified"] == 1 and counts["dependencies"] == 2
    assert snap["candidate_canonical_revisions"] == [snap["overlay_canonical_revision"]]

    # Reference: the pre-7A behaviour (every memory read fully re-verified, pages of one candidate).
    @contextmanager
    def no_snapshot(self):
        yield {"verifications": 0, "reuses": 0, "result": None, "end_check": "NOT_APPLICABLE"}

    monkeypatch.setattr(pm.PlayerIdentityMemory, "verified_snapshot", no_snapshot)
    real = ShadowReconciliationService.get_reconciliation_candidates
    pages = []

    def one_per_page(self, job_id, **kw):
        kw["limit"] = 1
        pages.append(kw["offset"])
        return real(self, job_id, **kw)

    monkeypatch.setattr(ShadowReconciliationService, "get_reconciliation_candidates", one_per_page)
    counts.update(verified=0, dependencies=0)
    slow = resolve_overlay_identity_map(mid, jid, store=st)
    assert len(pages) > 1 and counts["verified"] > len(pages)          # pre-7A: every read re-verified
    assert _semantic(slow) == _semantic(fast)


def test_snapshot_reverifies_when_sources_change_and_flags_dependency_drift(tmp_path, monkeypatch):
    st, mid, jid = _workspace(tmp_path, monkeypatch)
    memory = pm.PlayerIdentityMemory(mid, store=st)
    with memory.verified_snapshot() as snap:
        assert memory._load()[1] == "READY"
        memory._load()
        assert (snap["verifications"], snap["reuses"]) == (1, 1)
        # A cheap source input changes (roster/reference/review/manifest): the next read verifies again.
        audit = st.safe_resolve(Path("matches") / mid / "reviews" / "audit_history.jsonl")
        audit.parent.mkdir(parents=True, exist_ok=True)
        audit.write_bytes(b"")
        assert memory._load()[1] == "STALE" and snap["verifications"] == 2
        audit.unlink()
        memory._load()
    assert snap["end_check"] == "SOURCES_CHANGED_DURING_SNAPSHOT"    # a change inside the operation is reported

    with memory.verified_snapshot() as snap:
        memory._load()
        memory._load()
    assert snap["end_check"] == "UNCHANGED" and (snap["verifications"], snap["reuses"]) == (2, 1)

    manifest, _ = memory._load()
    state_files = set(memory._state()[2]["jobs"].get(jid, {}).values())
    dependency = st.safe_resolve(next(path for path, digest in manifest["dependencies"].items()
                                      if digest not in state_files))   # a gallery-only dependency (crop/features)
    original = dependency.read_bytes()
    with memory.verified_snapshot() as snap:
        assert memory._load()[1] == "READY"
        dependency.write_bytes(original + b"x")      # a gallery dependency changes mid-operation
        memory._load()                               # reused (dependencies are not re-hashed per read) ...
    assert snap["end_check"] == "SOURCES_CHANGED_DURING_SNAPSHOT"   # ... but the exit check detects it
    dependency.write_bytes(original)
    assert memory._load()[1] == "READY"              # outside a snapshot every read verifies, as before


def test_event_committed_during_mapping_is_reported_not_mixed(tmp_path, monkeypatch):
    st, mid, jid = _workspace(tmp_path, monkeypatch)
    real = ShadowReconciliationService.get_reconciliation_candidates
    fired = []

    def commit_mid_mapping(self, job_id, **kw):
        result = real(self, job_id, **kw)
        if not fired:
            fired.append(1)
            submit_identity_event(mid, IdentityEventSubmission(
                event_type="link_tracklets", job_id=jid, idempotency_key="mid-mapping-01", reviewer="QA",
                subject={"source_track_id": 104}, object={"source_track_id": 218}), store=st)
        return result

    monkeypatch.setattr(ShadowReconciliationService, "get_reconciliation_candidates", commit_mid_mapping)
    overlay = resolve_overlay_identity_map(mid, jid, store=st)
    snap = overlay["memory_snapshot"]
    assert snap["status"] == "SOURCES_CHANGED_DURING_MAPPING"
    assert snap["end_check"] == "SOURCES_CHANGED_DURING_SNAPSHOT"
    monkeypatch.setattr(ShadowReconciliationService, "get_reconciliation_candidates", real)
    again = resolve_overlay_identity_map(mid, jid, store=st)       # recomputed on the new sources
    assert again["memory_snapshot"]["status"] == "CONSISTENT"
    assert again["tracks"]["104"]["status"] == "PROVISIONAL" == again["tracks"]["218"]["status"]

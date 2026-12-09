"""Production player memory uses media time, verified artifacts and the human review log."""

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from fastapi import HTTPException

from src import api_router
from src.identity import RosterManager, build_tracklet_representations, submit_identity_decision
from src.identity.evidence_provenance import artifact_hash
from src.identity.human_review import list_review_audit_history
from src.identity.player_memory import PlayerIdentityMemory, _select_prototypes
from src.identity.reference_index import build_reference_embedding_index
from src.identity.rolling_memory import MemoryPolicy, RollingAppearanceMemory, replay_evidence
from src.identity.tracklet_crops import extract_tracklet_crops
from src.pipeline.feature_space import swin6_preprocessing
from src.storage import StorageConflictError
from src.storage.schemas import JobStatus
from test_identity_workflow import _make_jpeg_bytes
from test_video_evidence_sampling import evidence_job


def sample(timestamp, tracklet="trk_a", frame=0):
    return {"match_id": "match_a", "job_id": "job_a", "tracklet_id": tracklet,
            "timestamp_seconds": timestamp, "frame_id": frame, "sample_id": f"{tracklet}_{frame}",
            "canonical_player_id": "player_a", "player_id": "player_a", "review_id": "review_a"}


@pytest.mark.parametrize("window,fps", [(30, 30), (20, 25), (30, 29.97)])
def test_media_time_window_and_no_future_leakage(window, fps):
    policy = MemoryPolicy(identity_memory_short_window_seconds=window)
    samples = [sample(45.21, "trk_future", 1300), sample(0.0), sample(0.12, frame=3)]
    for age in (15, 20, window, window + 0.001):
        asof = 0.12 + age
        cache = replay_evidence(samples, "match_a", "job_a", policy, asof, "CAUSAL")
        rows = cache.get_recent_tracklets()
        if age <= window:
            assert rows[0]["last_seen_timestamp"] == 0.12
            assert rows[0]["last_seen_frame"] == 3
            assert rows[0]["canonical_player_id"] is None
            assert all("review_id" not in item for item in rows[0]["samples"])
        else:
            assert rows == []
    estimated = sample(900 / fps, frame=900)
    assert replay_evidence([estimated], "match_a", "job_a", policy, None, "RETROSPECTIVE").get_recent_tracklets()[0][
        "last_seen_timestamp"] == 900 / fps
    assert replay_evidence(samples, "match_a", "job_a", policy, None, "RETROSPECTIVE").get_recent_tracklets()[0][
        "canonical_player_id"] == "player_a"


def test_rolling_out_of_order_duplicates_bounds_restore_and_clear():
    cache = RollingAppearanceMemory("match_a", "job_a", MemoryPolicy(max_short_entries=2, short_term_max_bytes=1200))
    for item in [sample(4, "trk_z", 4), sample(2, "trk_b", 2), sample(3, "trk_c", 3), sample(3, "trk_c", 3)]:
        cache.add_or_update_tracklet(item)
    assert [entry["tracklet_id"] for entry in cache.get_recent_tracklets()] == ["trk_z", "trk_c"]
    assert cache.get_memory_statistics()["stored_feature_count"] == 2
    assert cache.get_memory_statistics()["short_term_bytes"] <= 1200
    assert RollingAppearanceMemory.restore_state(cache.snapshot_state()).snapshot_state() == cache.snapshot_state()
    cache.clear_job_scope()
    assert cache.get_memory_statistics()["short_term_bytes"] == 0
    with pytest.raises(ValueError, match="requires"):
        replay_evidence([], "match_a", "job_a", MemoryPolicy(), None, "CAUSAL")


def _parts(index=0):
    vector = np.zeros((6, 512), np.float32)
    vector[:, index] = 1
    return vector


@pytest.fixture
def prepared_memory(evidence_job):
    store, match, job, output = evidence_job
    stage = output / "stage_9_final.parquet"
    tracks = pd.read_parquet(stage)
    tracks["box_source"] = "original"
    tracks["track_confidence"] = tracks["conf"]
    tracks.to_parquet(stage)
    features = output / "stage_2b_embeddings.parquet"
    table = pq.read_table(features)
    rows = table.to_pandas()
    for i, row in rows.iterrows():
        vector = _parts()
        vector[:, int(row.frame_id) + 1] = 0.6
        rows.at[i, "embedding"] = vector.reshape(-1)
    import pyarrow as pa
    table = pa.Table.from_pandas(rows, preserve_index=False).replace_schema_metadata({
        b"sportsalgo.feature_space": json.dumps(swin6_preprocessing(384, 128, False)).encode(),
        b"sportsalgo.backend": b"bpbreid_swin6_candidate",
        b"sportsalgo.checkpoint_sha256": b"a" * 64,
    })
    pq.write_table(table, features)
    path = output / "pipeline_manifest.json"
    pipeline = json.loads(path.read_bytes())
    for item in pipeline["artifacts"]:
        item["sha256"] = artifact_hash(output / item["relative_path"])
    path.write_text(json.dumps(pipeline))
    build_tracklet_representations(match, job, store=store)
    extract_tracklet_crops(match, job, store=store)
    roster = RosterManager(store)
    team = roster.get_roster(match).teams[0].team_id
    first = roster.create_player(match, team_id=team, player_name="First")["player"]["player_id"]
    second = roster.create_player(match, team_id=team, player_name="Second")["player"]["player_id"]
    return store, match, job, output, first, second


def _review(store, match, job, track, action, player=None, key=None):
    return submit_identity_decision(match, job_id=job, track_id=track, action=action, player_id=player,
                                    idempotency_key=key, store=store)


def test_production_reviews_reassign_rebuild_and_corruption(prepared_memory, record_property):
    store, match, job, output, first, second = prepared_memory
    memory = PlayerIdentityMemory(match, store=store)
    assert api_router.get_identity_memory(match)["initialized"] is False
    initial = memory.rebuild_from_review_history(job)
    assert initial["confirmed_prototype_count"] == 0
    assert initial["quarantined_count"] > 0
    assert _review(store, match, job, 2, "defer")["identity_memory"]["confirmed_prototype_count"] == 0
    assert _review(store, match, job, 2, "mark_unknown")["identity_memory"]["confirmed_prototype_count"] == 0
    rejected = _review(store, match, job, 3, "reject", first)
    assert memory.get_cannot_link_history()[0]["review_id"] == rejected["review_id"]
    first_review = _review(store, match, job, 1, "manual_assign", first, "one")
    summary = first_review["identity_memory"]
    assert summary["confirmed_prototype_count"] >= 2
    assert summary["visibility_mask_status"] == ["ALL_ZERO_UNAVAILABLE"]
    prior = memory._ready()
    record_property("initialize_seconds", initial["statistics"]["rebuild_seconds"])
    record_property("update_seconds", summary["update_seconds"])
    record_property("cache_bytes", summary["short_term_bytes"])
    for key, value in summary["statistics"].items():
        record_property(key, value)
    assert memory.get_recent_tracklets(job, as_of_timestamp=300)["tracklets"] == []
    assert memory.get_retrospective_evidence(job)["samples"]
    assert memory.get_player_prototypes(first, expected_feature_space=prior["feature_space"])
    with pytest.raises(StorageConflictError, match="Incompatible"):
        memory.get_player_prototypes(first, expected_feature_space={})
    repeat = _review(store, match, job, 1, "manual_assign", first, "one")
    assert repeat["review_id"] == first_review["review_id"]
    assert memory.get_memory_summary()["memory_revision"] == prior["memory_revision"]
    with pytest.raises(StorageConflictError, match="idempotency"):
        _review(store, match, job, 1, "manual_assign", second, "one")
    moved = _review(store, match, job, 1, "reassign", second)
    reopened = PlayerIdentityMemory(match, store=store)
    assert api_router.get_player_identity_memory(match, first)["confirmed_prototype_count"] == 0
    assert api_router.get_player_identity_memory(match, second)["confirmed_prototype_count"] >= 2
    assert "embedding" not in json.dumps(api_router.get_identity_memory(match))
    event_path = reopened.root / "memory_events.jsonl"
    audit = [json.loads(line) for line in event_path.read_bytes().splitlines()]
    assert {event["type"] for event in audit if event.get("review_id") == moved["review_id"]} >= {
        "REVOKED", "REASSIGNED", "PROTOTYPE_ADMITTED",
    }
    assert len({event["event_id"] for event in audit}) == len(audit)
    state = reopened._ready()
    blob = reopened.root / state["memory_scope_id"] / (state["gallery_sha256"] + ".npz")
    with np.load(blob, allow_pickle=False) as arrays:
        assert arrays["embedding"].dtype == np.float32
    blob.write_bytes(b"invalid")
    assert reopened.get_memory_summary()["memory_health"] == "CORRUPT"
    assert reopened.rebuild_from_review_history(job)["memory_revision"] == state["memory_revision"]
    assert reopened.get_memory_summary()["memory_health"] == "READY"
    with pytest.raises(HTTPException):
        api_router.get_player_identity_memory(match, "../../other")
    with pytest.raises(HTTPException):
        api_router.get_identity_memory("match_unknown")


def test_static_reference_scope_exclusions_and_staleness(prepared_memory):
    store, match, job, _, first, second = prepared_memory
    roster = RosterManager(store)
    for i, category in enumerate(["Individual player photographs"] * 3 + ["Team group photographs"]):
        asset = store.save_reference_image(match, content=_make_jpeg_bytes(color=(40 + i, 120, 200)),
                                           original_filename=f"ref_{i}.jpg", category=category)
        roster.associate_reference(match, second if i == 2 else first, asset.asset_id)
    roster.archive_player(match, second)
    build_reference_embedding_index(match, job, store=store, requested_reid_backend="bpbreid_swin6_candidate",
                                    feature_extractor=lambda _: (_parts(), np.zeros(6, np.float32)))
    memory = PlayerIdentityMemory(match, store=store)
    assert memory.rebuild_from_review_history(job)["static_reference_count"] == 2
    state = memory._ready()
    gallery = memory.get_player_prototypes(first, expected_feature_space=state["feature_space"])
    assert {entry["collection"] for entry in gallery} == {"STATIC_REFERENCE"}
    assert len(gallery) == 2
    asset = store.get_reference_image(gallery[0]["asset_id"], match_id=match)[1]
    asset.write_bytes(b"changed photo")
    assert memory.get_memory_summary()["memory_health"] == "STALE"
    assert memory.rebuild_from_review_history(job)["static_reference_count"] == 1
    with store.get_match_video_abs_path(match).open("ab") as stream:
        stream.write(b"changed video")
    assert memory.get_memory_summary()["memory_health"] == "STALE"


def test_review_survives_projection_failure_and_recovery(prepared_memory, monkeypatch):
    store, match, job, _, first, _ = prepared_memory
    memory = PlayerIdentityMemory(match, store=store)
    memory.rebuild_from_review_history(job)
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            raise OSError("interrupted projection")
        patch.setattr(PlayerIdentityMemory, "_rebuild", fail)
        decision = _review(store, match, job, 1, "confirm", first)
    assert decision["identity_memory"]["memory_health"] == "NEEDS_REBUILD"
    assert list_review_audit_history(match, store=store)[0]["review_id"] == decision["review_id"]
    assert memory.get_memory_summary()["memory_health"] == "NEEDS_REBUILD"
    assert memory.rebuild_from_review_history(job)["confirmed_prototype_count"] >= 2
    assert memory.get_memory_summary()["memory_health"] == "READY"


def test_legacy_embeddings_remain_readable_without_trusting_unknown_preprocessing(evidence_job):
    store, match, job, _, = evidence_job
    extract_tracklet_crops(match, job, store=store)
    memory = PlayerIdentityMemory(match, store=store)
    result = memory.rebuild_from_review_history(job)
    assert result == {"initialized": False, "memory_health": "UNVERIFIED_FEATURE_SPACE"}
    assert memory.get_memory_summary()["initialized"] is False


def test_compatible_second_job_reuses_evidence_and_deduplicates_prototypes(prepared_memory):
    store, match, job, output, first, _ = prepared_memory
    _review(store, match, job, 1, "confirm", first)
    memory = PlayerIdentityMemory(match, store=store)
    first_state = memory._ready()
    second_job = "job_second"
    store.create_job(match, pipeline_id="deep_eiou_swin6", pipeline_name="Test",
                     configuration={"reid_sha256": "a" * 64, "identity_memory_short_window_seconds": 20},
                     job_id=second_job, status=JobStatus.COMPLETED)
    other = store.get_job_output_dir(match, second_job)
    for stage in ("stage_9_final.parquet", "stage_2b_embeddings.parquet"):
        (other / stage).write_bytes((output / stage).read_bytes())
    manifest = json.loads((output / "pipeline_manifest.json").read_bytes())
    (other / "pipeline_manifest.json").write_text(json.dumps({**manifest, "job_id": second_job}))
    build_tracklet_representations(match, second_job, store=store)
    extract_tracklet_crops(match, second_job, store=store)
    reused = memory.rebuild_from_review_history(second_job)
    assert reused["memory_scope_id"] == first_state["memory_scope_id"]
    assert reused["short_term_window_seconds"] == 20
    assert reused["confirmed_prototype_count"] == len(first_state["confirmed_prototypes"])
    assert all(item["canonical_player_id"] is None for item in memory.get_retrospective_evidence(second_job)["samples"])
    _review(store, match, second_job, 1, "manual_assign", first)
    new_state = memory._ready()
    assert new_state["confirmed_prototypes"] == first_state["confirmed_prototypes"]
    assert any(item.get("reason") == "DUPLICATE_CROP" for item in new_state["quarantine"])


def test_protected_anchor_outlier_capacity_and_quality():
    def prototype(index, parts, sharpness):
        return ({"sample_id": str(index), "crop_sha256": str(index), "bbox_height": 120, "frame_id": index * 15,
                 "detector_confidence": 0.9, "sharpness_measure": sharpness},
                (parts, np.zeros(6, np.float32)))
    anchor = prototype(0, _parts(), 80)
    redundant = prototype(1, _parts(), 100)
    outlier = prototype(2, _parts(4), 200)
    diverse = prototype(3, (_parts() + _parts(2)) / np.sqrt(2), 90)
    selected, quarantined = _select_prototypes({"player_a": [[anchor], [outlier, redundant, diverse]]}, MemoryPolicy())
    assert [item["sample_id"] for item, _ in selected] == ["0", "3"]
    assert {item["reason"] for item in quarantined} == {"PROTECTED_ANCHOR_OUTLIER", "REDUNDANT_EXEMPLAR"}
    selected, quarantined = _select_prototypes({"player_a": [[anchor], [diverse]]}, MemoryPolicy(max_confirmed_prototypes=1))
    assert len(selected) == 1 and quarantined[0]["reason"] == "PROTOTYPE_CAPACITY"

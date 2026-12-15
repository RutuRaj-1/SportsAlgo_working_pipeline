"""Fixture preparation and spawn-safe child-process entry points for tests/test_identity_generation_jobs.py."""

from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path
from typing import Any

WAIT = 120.0


def prepare_generation_fixture(store, match_id: str, job_id: str, output: Path, *, extra_tracks: int = 0) -> None:
    """Upgrade the small real-MP4 evidence fixture so the full identity generation can run end to end:
    Stage 9 columns required by the tracklet layer and a verified Swin6 feature-space signature on Stage 2b.
    ``extra_tracks`` adds more genuine tracklets (copies of track 1 on other detection indices)."""
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    from src.identity.evidence_provenance import artifact_hash
    from src.pipeline.feature_space import swin6_preprocessing

    stage = output / "stage_9_final.parquet"
    tracks = pd.read_parquet(stage)
    base = tracks[(tracks.track_id == 1) & (~tracks.is_synthetic)].copy()
    rows = [tracks]
    for extra in range(extra_tracks):
        clone = base.copy()
        clone["track_id"] = 10 + extra
        clone["src_det_idx"] = 10 + extra
        rows.append(clone)
    tracks = pd.concat(rows, ignore_index=True)
    tracks["box_source"] = np.where(tracks["is_synthetic"], "backfill", "original")
    tracks["track_confidence"] = tracks["conf"]
    tracks.to_parquet(stage)

    features = output / "stage_2b_embeddings.parquet"
    table = pq.read_table(features).to_pandas()
    extra_rows = []
    for extra in range(extra_tracks):
        for fid in base.frame_id:
            vector = np.zeros(3072, np.float32)
            vector[(int(fid) + 7 * (extra + 1)) % 3072] = 1
            extra_rows.append({"frame_id": int(fid), "det_idx": 10 + extra, "embed_valid": True,
                               "embed_skip_reason": "", "embedding": vector,
                               "part_visibility": np.zeros(6, np.float32)})
    if extra_rows:
        table = pd.concat([table, pd.DataFrame(extra_rows)], ignore_index=True)
    for i, row in table.iterrows():
        vector = np.zeros((6, 512), np.float32)
        vector[:, 0] = 1
        vector[:, (int(row.frame_id) + 1 + 13 * int(row.det_idx)) % 512] = 0.6
        table.at[i, "embedding"] = vector.reshape(-1)
    arrow = pa.Table.from_pandas(table, preserve_index=False).replace_schema_metadata({
        b"sportsalgo.feature_space": json.dumps(swin6_preprocessing(384, 128, False)).encode(),
        b"sportsalgo.backend": b"bpbreid_swin6_candidate",
        b"sportsalgo.checkpoint_sha256": b"a" * 64,
    })
    pq.write_table(arrow, features)
    path = output / "pipeline_manifest.json"
    pipeline = json.loads(path.read_bytes())
    for item in pipeline["artifacts"]:
        item["sha256"] = artifact_hash(output / item["relative_path"])
    path.write_text(json.dumps(pipeline))


def _report(queue, **payload: Any) -> None:
    queue.put({"pid": os.getpid(), **payload})


def _no_swin(monkeypatch_target=None):
    """Reference index must not load the real Swin6 model in tests (no reference images exist)."""
    import src.identity.reference_index as ri

    def refuse(*_args, **_kwargs):
        raise AssertionError("Swin6 runtime must not be loaded by this fixture")
    ri._get_swin6_runtime = refuse


def pausing_worker(store_root: str, match_id: str, job_id: str, pause_after: int, paused, queue) -> None:
    """C/J: a real worker that pauses (still owning the job) after ``pause_after`` tracklet checkpoints."""
    try:
        os.environ["SPORTSALGO_DATA_ROOT"] = store_root
        _no_swin()
        import src.identity.tracklet_crops as tc
        from src.identity.generation_worker import run_job

        original = tc._write_checkpoint
        state = {"written": 0}

        def write_then_pause(*args, **kwargs):
            original(*args, **kwargs)
            state["written"] += 1
            if state["written"] >= pause_after:
                paused.set()
                time.sleep(WAIT * 10)  # killed by the parent
        tc._write_checkpoint = write_then_pause
        _report(queue, name="pausing", code=run_job(store_root, match_id, job_id))
    except BaseException as exc:  # noqa: BLE001
        _report(queue, name="pausing", error=repr(exc), trace=traceback.format_exc())


def plain_worker(store_root: str, match_id: str, job_id: str, queue) -> None:
    """Run the production worker entry (with the Swin6 guard) in a fresh process."""
    try:
        os.environ["SPORTSALGO_DATA_ROOT"] = store_root
        _no_swin()
        from src.identity.generation_worker import run_job

        _report(queue, name="plain", code=run_job(store_root, match_id, job_id))
    except BaseException as exc:  # noqa: BLE001
        _report(queue, name="plain", error=repr(exc), trace=traceback.format_exc())


def failing_worker(store_root: str, match_id: str, job_id: str, queue) -> None:
    """H: an unexpected exception during tracklet processing."""
    try:
        os.environ["SPORTSALGO_DATA_ROOT"] = store_root
        _no_swin()
        import src.identity.tracklet_crops as tc
        from src.identity.generation_worker import run_job

        def boom(*_args, **_kwargs):
            raise RuntimeError("simulated decoder crash")
        tc._evaluate_crop = boom
        _report(queue, name="failing", code=run_job(store_root, match_id, job_id))
    except BaseException as exc:  # noqa: BLE001
        _report(queue, name="failing", error=repr(exc), trace=traceback.format_exc())


def hold_lock_worker(lock_path: str, acquired, release, queue) -> None:
    """B/K/L: hold an arbitrary interprocess lock (GPU slot or generation lock) until released."""
    try:
        from src.storage.process_lock import interprocess_lock

        with interprocess_lock(Path(lock_path), timeout=WAIT, label="test holder"):
            acquired.set()
            release.wait(WAIT * 5)
        _report(queue, name="hold", ok=True)
    except BaseException as exc:  # noqa: BLE001
        _report(queue, name="hold", error=repr(exc))


def submit_worker(store_root: str, match_id: str, source_job_id: str, start, queue) -> None:
    """E: concurrent submissions from independent processes (no execution)."""
    try:
        os.environ["SPORTSALGO_DATA_ROOT"] = store_root
        from src.identity import generation_jobs as gj
        from src.storage import LocalStorageService

        store = LocalStorageService(store_root)
        start.wait(WAIT)
        code, body = gj.submit(store, match_id, gj.IdentityGenerationConfig(job_id=source_job_id))
        _report(queue, name="submit", code=code, job_id=body["identity_generation_job_id"], outcome=body["outcome"])
    except BaseException as exc:  # noqa: BLE001
        _report(queue, name="submit", error=repr(exc), trace=traceback.format_exc())

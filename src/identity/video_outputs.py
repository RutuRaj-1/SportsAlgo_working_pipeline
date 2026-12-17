"""Phase 8B: RAW / PROPOSED / CANONICAL annotated video outputs as persistent background render jobs.

* One renderer (``render_overlay.render``) for every mode; only the overlay map differs:
  - RAW: no identity map (original Stage 9 track IDs);
  - PROPOSED: machine grouping proposals of ONE proposal run (``G001 | PROPOSED`` / ``| REVIEW REQUIRED``;
    assisted extensions ``| PROPOSED EXTENSION`` vs ``| HUMAN-LINKED MEMBER``); never VERIFIED, never a canonical
    P-number, never an identity event;
  - CANONICAL: the existing human-authorised canonical overlay (``resolve_overlay_identity_map``).
* Outputs live in their own registry ``matches/<m>/video_outputs/<job>/<render_id>/`` and are NEVER registered in
  ``pipeline_manifest.json``, so rendering cannot touch identity-memory or evidence fingerprints (D21 holds by
  construction). The legacy ``POST /annotated-video`` route keeps its own ``annotated_overlay.mp4``.
* A render ID is the digest of its semantic dependencies (mode, sources, proposal run / canonical mapping revision,
  render config, renderer version). Publication is atomic: the video is moved into place, then ``provenance.json``
  (the publication marker) is written; a directory without provenance is never listed.
* Media timing: frames are decoded sequentially (D19); the output keeps the source frame count. A source whose media
  clock is not CONSTANT_FRAME_RATE is re-timed to nominal fps and flagged ``NOMINAL_FPS_RETIMED`` (never silently).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from src.storage import LocalStorageService, StorageError, get_local_store
from src.storage.local_store import (StorageConflictError, StorageNotFoundError, StorageValidationError, _utc_now)
from src.storage.process_lock import StorageLockTimeoutError, interprocess_lock
from src.storage.schemas import JobManifest, JobStatus

from . import generation_jobs as gj
from .evidence_provenance import STAGE9, artifact_hash
from .identity_lock import identity_lock_path
from .rolling_memory import json_bytes

JOB_TYPE = "video_render"
JOB_PREFIX = "irv_"
SCHEMA_VERSION = "1.0.0"
RENDERER_VERSION = "render_overlay_v2+identity_draw_order_v1+proposal_overlay_v1"
OUTPUTS_DIR = "video_outputs"
MODES = ("RAW", "PROPOSED", "CANONICAL")
RENDER_STAGES = {"inputs": (0, 10, "Resolving overlay map and dependencies"),
                 "rendering": (10, 80, "Rendering frames (sequential decode)"),
                 "encoding": (80, 92, "Encoding browser-compatible MP4"),
                 "verification": (92, 97, "Verifying decoded output"),
                 "publication": (97, 99, "Publishing video")}


class RenderRequest(BaseModel):
    mode: Literal["RAW", "PROPOSED", "CANONICAL"]
    proposal_run_id: Optional[str] = Field(None, max_length=64)
    scale: float = Field(1.0, ge=0.25, le=1.0)
    codec: Literal["H264", "MP4V"] = "H264"
    include_audio: bool = True


# ---------------------------------------------------------------------------------------------------------------
# Overlay maps
# ---------------------------------------------------------------------------------------------------------------
def resolve_proposal_overlay_map(store: LocalStorageService, match_id: str, job_id: str,
                                 proposal_run_id: str) -> Dict[str, Any]:
    """Overlay map for ONE proposal run (read-only). Labels are run-scoped: G-labels of different runs are unrelated."""
    from .grouping import GroupingProposalService

    service = GroupingProposalService(match_id, store=store)
    loaded = service.load_run(proposal_run_id)
    content = loaded["content"]
    if content["job_id"] != job_id:
        raise StorageValidationError(f"Proposal run {proposal_run_id} belongs to job {content['job_id']}, not {job_id}.")
    tracks: Dict[str, Dict[str, Any]] = {}
    for group in content["groups"]:
        gaps = {g["to"]: g["genuine_gap_seconds"] for g in group["genuine_gaps"]}
        for index, member in enumerate(group["members"]):
            if group["kind"] == "MACHINE_GROUP":
                status = "PROPOSED" if group["status"] == "PROPOSED" else "PROPOSED_REVIEW_REQUIRED"
            elif member["role"] == "AUTHORITATIVE_MEMBER":
                status = "PROPOSAL_AUTHORITATIVE_MEMBER"
            else:
                status = "PROPOSED_EXTENSION"
            tracks[str(member["source_track_id"])] = {
                "status": status, "track_id": member["source_track_id"], "tracklet_id": member["tracklet_id"],
                "proposal_label": group["proposal_label"], "proposal_group_id": group["proposal_group_id"],
                "proposal_group_status": group["status"], "review_flags": group["review_flags"],
                "is_reappearance": index > 0, "gap_seconds": gaps.get(member["tracklet_id"]),
                "canonical_identity_id": member.get("canonical_identity_id"),
            }
    for row in content["unresolved"]:
        tid = int(row["tracklet_id"].split("_", 1)[1])
        tracks.setdefault(str(tid), {"status": "UNKNOWN", "track_id": tid, "tracklet_id": row["tracklet_id"],
                                     "unresolved_reason": row["reason"]})
    basis = {"proposal_run_id": proposal_run_id, "content_sha256": loaded["manifest"]["content_sha256"],
             "tracks": {k: [v["status"], v.get("proposal_group_id")] for k, v in sorted(tracks.items())}}
    return {
        "schema_version": SCHEMA_VERSION, "mapping_mode": "PROPOSED", "match_id": match_id, "job_id": job_id,
        "proposal_run_id": proposal_run_id, "proposal_mode": content["mode"],
        "proposal_content_sha256": loaded["manifest"]["content_sha256"],
        "proposal_run_freshness": service.freshness(proposal_run_id, loaded["manifest"]),
        "source_video_sha256": content["dependencies"].get("source_video_sha256"),
        "reconciliation_run_id": content["dependencies"].get("reconciliation_run_id"),
        "identity_mapping_revision": hashlib.sha256(json_bytes(basis)).hexdigest()[:16],
        "proposal_groups_count": len(content["groups"]),
        "verified_tracklets_count": 0, "verified_players_count": 0, "authoritative": False, "tracks": tracks,
    }


def overlay_for_mode(store: LocalStorageService, match_id: str, job_id: str, request: RenderRequest
                     ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """(overlay map or None for RAW, semantic dependencies). Read-only (memoised inside a read snapshot)."""
    from .read_snapshot import memoized

    key = ("overlay_for_mode", str(store.root), match_id, job_id, json.dumps(request.model_dump(mode="json"),
                                                                             sort_keys=True))
    return memoized(key, lambda: _overlay_for_mode_uncached(store, match_id, job_id, request))


def _overlay_for_mode_uncached(store: LocalStorageService, match_id: str, job_id: str, request: RenderRequest
                               ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    from .canonical_store import _job_source_video

    out = store.get_job_output_dir(match_id, job_id)
    deps: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "renderer_version": RENDERER_VERSION, "match_id": match_id,
        "job_id": job_id, "mode": request.mode, "stage_9_sha256": artifact_hash(out / STAGE9),
        "source_video_sha256": _job_source_video(store, match_id, job_id),
        "render_config": {"scale": request.scale, "codec": request.codec, "include_audio": request.include_audio},
    }
    overlay: Optional[Dict[str, Any]] = None
    if request.mode == "PROPOSED":
        if not request.proposal_run_id:
            raise StorageValidationError("PROPOSED mode requires proposal_run_id.")
        overlay = resolve_proposal_overlay_map(store, match_id, job_id, request.proposal_run_id)
        deps.update(proposal_run_id=request.proposal_run_id, proposal_content_sha256=overlay["proposal_content_sha256"],
                    proposal_run_freshness=overlay["proposal_run_freshness"]["status"])
    elif request.mode == "CANONICAL":
        from . import resolve_overlay_identity_map

        overlay = resolve_overlay_identity_map(match_id, job_id, store=store)
        deps.update(identity_mapping_revision=overlay.get("identity_mapping_revision"),
                    canonical_revision=(overlay.get("canonical_projection") or {}).get("projection_revision"),
                    reconciliation_run_id=overlay.get("reconciliation_run_id"))
    if overlay is not None:
        deps["overlay_map_sha256"] = hashlib.sha256(json.dumps(overlay, sort_keys=True, default=str).encode()).hexdigest()
    return overlay, deps


def render_id_of(deps: Dict[str, Any]) -> str:
    # Freshness of the proposal run at render time is provenance, not identity of the output.
    semantic = {k: v for k, v in deps.items() if k != "proposal_run_freshness"}
    return "rv_" + hashlib.sha256(json_bytes(semantic)).hexdigest()[:20]


# ---------------------------------------------------------------------------------------------------------------
# Registry (read-only views)
# ---------------------------------------------------------------------------------------------------------------
def _job_root(store: LocalStorageService, match_id: str, job_id: str) -> Path:
    store.validate_identifier(job_id, "job_id")
    return store.safe_resolve(Path("matches") / store.validate_identifier(match_id, "match_id") / OUTPUTS_DIR / job_id)


def _render_dir(store: LocalStorageService, match_id: str, job_id: str, render_id: str) -> Path:
    clean = store.validate_identifier(render_id, "render_id")
    if not clean.startswith("rv_"):
        raise StorageValidationError("Render IDs start with 'rv_'.")
    return _job_root(store, match_id, job_id) / clean


def load_render(store: LocalStorageService, match_id: str, job_id: str, render_id: str) -> Dict[str, Any]:
    directory = _render_dir(store, match_id, job_id, render_id)
    path = directory / "provenance.json"
    if not path.is_file():
        raise StorageNotFoundError(f"Video output '{render_id}' not found (or not published).")
    provenance = json.loads(path.read_bytes())
    video = directory / "video.mp4"
    integrity = "VERIFIED" if video.is_file() and artifact_hash(video) == provenance["output"]["sha256"] else "CORRUPT"
    return {**provenance, "integrity_status": integrity}


def render_freshness(store: LocalStorageService, match_id: str, job_id: str, provenance: Dict[str, Any]) -> Dict[str, Any]:
    request = RenderRequest(mode=provenance["mode"], proposal_run_id=provenance["dependencies"].get("proposal_run_id"),
                            **provenance["dependencies"]["render_config"])
    try:
        _, deps = overlay_for_mode(store, match_id, job_id, request)
    except (StorageError, OSError, ValueError) as exc:
        return {"status": "STALE", "changed_dependencies": ["UNRESOLVABLE"], "error": f"{type(exc).__name__}: {exc}"}
    old = provenance["dependencies"]
    changed = sorted(k for k in set(old) | set(deps) if k != "proposal_run_freshness" and old.get(k) != deps.get(k))
    if deps.get("proposal_run_freshness") == "STALE":
        changed.append("proposal_run_freshness")
    return {"status": "STALE" if changed else "CURRENT", "changed_dependencies": changed}


def list_outputs(store: LocalStorageService, match_id: str, job_id: str, *, with_freshness: bool = True
                 ) -> List[Dict[str, Any]]:
    root = _job_root(store, match_id, job_id)
    if not root.is_dir():
        return []
    rows = []
    for folder in sorted(root.iterdir()):
        if not (folder.is_dir() and folder.name.startswith("rv_") and (folder / "provenance.json").is_file()):
            continue
        p = load_render(store, match_id, job_id, folder.name)
        row = {k: p.get(k) for k in ("render_id", "mode", "created_at", "publication_status", "integrity_status")}
        row.update(proposal_run_id=p["dependencies"].get("proposal_run_id"),
                   canonical_revision=p["dependencies"].get("canonical_revision"),
                   output={k: p["output"].get(k) for k in ("codec", "width", "height", "frame_count", "duration_seconds",
                                                          "bytes", "sha256", "audio")},
                   download_url=f"/api/matches/{match_id}/jobs/{job_id}/videos/{p['render_id']}/download")
        if with_freshness:
            row["freshness"] = render_freshness(store, match_id, job_id, p)
        rows.append(row)
    rows.sort(key=lambda r: (r.get("created_at") or "", r["render_id"]))
    return rows


def video_path(store: LocalStorageService, match_id: str, job_id: str, render_id: str) -> Path:
    provenance = load_render(store, match_id, job_id, render_id)
    if provenance["integrity_status"] != "VERIFIED":
        raise StorageConflictError("Video output failed checksum verification.")
    return _render_dir(store, match_id, job_id, render_id) / "video.mp4"


# ---------------------------------------------------------------------------------------------------------------
# Encoding helpers
# ---------------------------------------------------------------------------------------------------------------
def encoder_status() -> Dict[str, Any]:
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        out = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=30).stdout
        return {"h264_available": "libx264" in out, "encoder": "libx264" if "libx264" in out else None,
                "ffmpeg": Path(exe).name, "imageio_ffmpeg_version": imageio_ffmpeg.__version__}
    except Exception as exc:  # noqa: BLE001 - reported, never assumed
        return {"h264_available": False, "encoder": None, "error": f"{type(exc).__name__}: {exc}"}


def _transcode_h264(src: Path, dst: Path, audio_source: Optional[Path]) -> Dict[str, Any]:
    import imageio_ffmpeg

    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(src)]
    if audio_source is not None:
        cmd += ["-i", str(audio_source), "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "copy"]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-profile:v", "high",
            "-fps_mode", "passthrough", "-movflags", "+faststart", str(dst)]
    subprocess.run(cmd, check=True, timeout=7200)
    probe = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(dst)], capture_output=True,
                           text=True).stderr
    return {"audio": "COPIED_FROM_SOURCE" if "Audio:" in probe else "NONE"}


def _count_frames(path: Path) -> Tuple[int, int, int, float]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    count = 0
    while cap.grab():   # sequential, no seeking (D19)
        count += 1
    cap.release()
    return count, width, height, fps


def _render_frames(out_dir: Path, video: Path, target: Path, scale: float, overlay: Optional[Dict[str, Any]]) -> None:
    """Indirection so tests can substitute a tiny writer; production uses the one shared renderer."""
    from src.exp_det_track.render_overlay import render

    render(exp_id=str(out_dir), video_path=str(video), out_path=str(target), scale=scale, identity_overlay=overlay)


# ---------------------------------------------------------------------------------------------------------------
# Render (worker side)
# ---------------------------------------------------------------------------------------------------------------
def _sweep_abandoned_staging(job_root: Path, render_id: str) -> int:
    """Remove ``.tmp_<render_id>_*`` staging directories (caller holds the render_id staging lock). Never touches
    published render directories, other render IDs or lock files."""
    removed = 0
    if job_root.is_dir():
        for folder in job_root.glob(f".tmp_{render_id}_*"):
            if folder.is_dir() and folder.parent == job_root:
                shutil.rmtree(folder, ignore_errors=True)
                removed += 1
    return removed


def sweep_if_idle(store: LocalStorageService, match_id: str, job_id: str, render_id: str) -> Optional[int]:
    """Remove staging left by a worker killed after publication; skipped (None) while a renderer holds the lock."""
    try:
        with interprocess_lock(identity_lock_path(store, match_id, f"render_staging_{render_id}"), timeout=0.0,
                               label=f"video render {render_id}"):
            return _sweep_abandoned_staging(_job_root(store, match_id, job_id), render_id)
    except StorageLockTimeoutError:
        return None


def render_video(store: LocalStorageService, match_id: str, job_id: str, request: RenderRequest,
                 progress: Optional[Callable[..., None]] = None) -> Dict[str, Any]:
    from .canonical_store import load_job_observations

    report = progress or (lambda *a, **k: None)
    report("inputs", 0, 1, {"mode": request.mode})
    started = time.perf_counter()
    overlay, deps = overlay_for_mode(store, match_id, job_id, request)
    if request.mode == "PROPOSED" and deps["proposal_run_freshness"] != "CURRENT":
        raise StorageConflictError("STALE_DEPENDENCY: the proposal run is STALE; regenerate proposals before rendering.")
    render_id = render_id_of(deps)
    final_dir = _render_dir(store, match_id, job_id, render_id)
    if (final_dir / "provenance.json").is_file():
        existing = load_render(store, match_id, job_id, render_id)
        if existing["integrity_status"] == "VERIFIED":
            sweep_if_idle(store, match_id, job_id, render_id)
            return {"render_id": render_id, "idempotent_reuse": True, "provenance": existing}
    video = store.get_match_video_abs_path(match_id)
    if video is None or not video.is_file():
        raise StorageNotFoundError("MISSING_SOURCE_VIDEO: the match source video is not available on disk.")
    out_dir = store.get_job_output_dir(match_id, job_id)
    obs = load_job_observations(store, match_id, job_id)
    clock = obs.clock_provenance or {}
    # One renderer per render_id (interprocess, never blocking): whoever holds this lock knows every existing
    # staging directory of the same render_id was abandoned by a killed worker and may be swept.
    staging_lock = identity_lock_path(store, match_id, f"render_staging_{render_id}")
    try:
        held = interprocess_lock(staging_lock, timeout=0.0, label=f"video render {render_id}")
        held.__enter__()
    except StorageLockTimeoutError:
        raise StorageConflictError(f"RENDER_IN_PROGRESS: {render_id} is being rendered by another worker.") from None
    try:
        swept = _sweep_abandoned_staging(_job_root(store, match_id, job_id), render_id)
        work = _job_root(store, match_id, job_id) / f".tmp_{render_id}_{uuid.uuid4().hex[:8]}"
        work.mkdir(parents=True, exist_ok=True)
        try:
            raw = work / "render_mp4v.mp4"
            report("rendering", 0, 1, None)
            t0 = time.perf_counter()
            _render_frames(out_dir, video, raw, request.scale, overlay)
            render_seconds = time.perf_counter() - t0
            encoder = encoder_status()
            final_tmp, audio, codec = raw, "NONE", "mp4v"
            report("encoding", 0, 1, {"encoder": encoder.get("encoder")})
            t1 = time.perf_counter()
            if request.codec == "H264" and encoder["h264_available"]:
                final_tmp = work / "render_h264.mp4"
                audio = _transcode_h264(raw, final_tmp, video if request.include_audio else None)["audio"]
                codec = "h264"
            encode_seconds = time.perf_counter() - t1
            report("verification", 0, 1, None)
            frames, width, height, fps = _count_frames(final_tmp)
            meta = store.get_video_metadata(match_id)
            expected = int(getattr(meta, "frame_count", 0) or 0)
            if frames == 0 or (expected and frames != expected):
                raise StorageConflictError(f"RENDER_VERIFICATION_FAILED: decoded {frames} frames, expected {expected}.")
            _, deps_after = overlay_for_mode(store, match_id, job_id, request)
            if render_id_of(deps_after) != render_id:
                raise StorageConflictError("STALE_DEPENDENCY: render inputs changed during rendering; nothing was published.")
            report("publication", 0, 1, None)
            lock = identity_lock_path(store, match_id, "video_outputs")
            with interprocess_lock(lock, timeout=30.0, label=f"video outputs ({match_id})"):
                if (final_dir / "provenance.json").is_file():
                    return {"render_id": render_id, "idempotent_reuse": True,
                            "provenance": load_render(store, match_id, job_id, render_id)}
                final_dir.mkdir(parents=True, exist_ok=True)
                os.replace(final_tmp, final_dir / "video.mp4")
                sha = artifact_hash(final_dir / "video.mp4")
                provenance = {
                    "schema_version": SCHEMA_VERSION, "render_id": render_id, "match_id": match_id, "job_id": job_id,
                    "mode": request.mode, "dependencies": deps, "authoritative": False,
                    "output": {"sha256": sha, "bytes": (final_dir / "video.mp4").stat().st_size, "codec": codec,
                               "container": "mp4", "faststart": codec == "h264", "pixel_format": "yuv420p" if codec == "h264" else None,
                               "width": width, "height": height, "frame_count": frames, "fps": round(fps, 3),
                               "duration_seconds": round(frames / fps, 3) if fps else None, "audio": audio},
                    "media_timing": {"clock_status": clock.get("status"), "classification": clock.get("classification"),
                                     "timing": "SOURCE_FRAME_RATE_PRESERVED"
                                     if clock.get("classification") == "CONSTANT_FRAME_RATE" else "NOMINAL_FPS_RETIMED"},
                    "encoder": encoder, "publication_status": "PUBLISHED", "created_at": _utc_now(),
                    "metrics": {"render_seconds": round(render_seconds, 2), "encode_seconds": round(encode_seconds, 2),
                            "abandoned_staging_removed": swept,
                                "total_seconds": round(time.perf_counter() - started, 2)},
                }
                from src.pipeline.image_artifacts import atomic_write

                atomic_write(final_dir / "provenance.json", json_bytes(provenance))   # publication marker (last)
                atomic_write(_job_root(store, match_id, job_id) / f"latest_{request.mode.lower()}.json",
                             json_bytes({"render_id": render_id, "updated_at": _utc_now()}))
            return {"render_id": render_id, "idempotent_reuse": False, "provenance": provenance}
        finally:
            shutil.rmtree(work, ignore_errors=True)
    finally:
        held.__exit__(None, None, None)


# ---------------------------------------------------------------------------------------------------------------
# Background job (irv_, own "render" lane)
# ---------------------------------------------------------------------------------------------------------------
def submit(store: LocalStorageService, match_id: str, job_id: str, request: RenderRequest, *,
           enqueue: Optional[Callable] = None) -> Tuple[int, Dict[str, Any]]:
    store.get_match(match_id)
    job = store.get_job(job_id, match_id=match_id)
    if job.get("pipeline_id") == "input_analysis" or job.get("status") != JobStatus.COMPLETED.value:
        raise StorageConflictError("Rendering requires a completed CV tracking job of this match.")
    _, deps = overlay_for_mode(store, match_id, job_id, request)
    if request.mode == "PROPOSED" and deps["proposal_run_freshness"] != "CURRENT":
        raise StorageConflictError("STALE_DEPENDENCY: the proposal run is STALE; regenerate proposals before rendering.")
    render_id = render_id_of(deps)
    base = JOB_PREFIX + render_id[3:]
    should_enqueue = False
    with interprocess_lock(identity_lock_path(store, match_id, "identity_job_submit"), timeout=10.0,
                           label=f"identity job submission ({match_id})"):
        root = gj.jobs_root(store, match_id)
        existing = sorted((gj.read_job(store, match_id, f.name) for f in sorted(root.iterdir())
                           if (f.name == base or f.name.startswith(base + "_")) and (f / "job.json").is_file())
                          if root.is_dir() else [], key=lambda j: j.created_at)
        active = [j for j in existing if j.status in gj.ACTIVE]
        published = (_render_dir(store, match_id, job_id, render_id) / "provenance.json").is_file()
        if active:
            jid, outcome = active[-1].job_id, "DEDUPLICATED"
        elif published and existing and existing[-1].status == JobStatus.COMPLETED:
            jid, outcome = existing[-1].job_id, "REUSED_COMPLETED"
        elif existing and existing[-1].status in {JobStatus.FAILED, JobStatus.CANCELLED}:
            jid, outcome = existing[-1].job_id, "RESUMED"
            try:
                with interprocess_lock(gj.ownership_lock_path(store, match_id, jid), timeout=0.0,
                                       label="identity job ownership"):
                    gj._requeue(store, match_id, jid, reason="resubmitted", event_type="job_requeued", automatic=False)
            except StorageLockTimeoutError:
                raise StorageConflictError("Render job is busy; retry shortly.") from None
            should_enqueue = True
        else:
            jid = base if not existing else f"{base}_{uuid.uuid4().hex[:8]}"
            outcome, should_enqueue = "CREATED", True
            folder = gj.job_dir(store, match_id, jid)
            (folder / "logs").mkdir(parents=True, exist_ok=True)
            now = _utc_now()
            gj.write_execution(store, match_id, jid, {"attempt": 0, "automatic_recoveries": 0, "history": []})
            gj._write_job(store, match_id, JobManifest(
                job_id=jid, match_id=match_id, created_at=now, updated_at=now, started_at=None, job_type=JOB_TYPE,
                pipeline_id=JOB_TYPE, pipeline_name=f"Annotated video render ({request.mode})",
                configuration={"source_job_id": job_id, "request": request.model_dump(mode="json"),
                               "render_id": render_id, "operation": JOB_TYPE, "schema_version": SCHEMA_VERSION},
                input_assets={"source_cv_job_id": job_id}, status=JobStatus.QUEUED, progress_pct=0,
                current_stage="Queued (waiting for render worker)",
                output_dir_rel=store._to_store_rel(store.get_job_output_dir(match_id, job_id))))
            gj.append_event(store, match_id, jid, "job_created", JobStatus.QUEUED,
                            f"Render job {jid} accepted ({request.mode}).", {"render_id": render_id})
    if outcome == "REUSED_COMPLETED":
        sweep_if_idle(store, match_id, job_id, render_id)
    if should_enqueue and enqueue is not None:
        enqueue(store.root, match_id, jid)
    body = gj.job_status(store, match_id, jid, event_limit=10)
    body.update(outcome=outcome, render_id=render_id)
    return (200 if outcome == "REUSED_COMPLETED" else 202), body


def execute_render(store, match_id, job_id, job, execution, report) -> int:
    from .generation_worker import EXIT_COMPLETED, _fail

    source = job.configuration["source_job_id"]
    request = RenderRequest.model_validate(job.configuration["request"])
    try:
        result = render_video(store, match_id, source, request, progress=report)
    except StorageLockTimeoutError as exc:
        return _fail(store, match_id, job_id, execution, f"LOCK_CONTENTION: {exc}", recoverable=True,
                     stage="Failed (lock contention)")
    except StorageNotFoundError as exc:
        return _fail(store, match_id, job_id, execution, str(exc), recoverable=False, stage="Failed (missing input)")
    except StorageConflictError as exc:
        return _fail(store, match_id, job_id, execution, str(exc), recoverable=True, stage="Failed (stale or invalid)")
    except Exception as exc:  # noqa: BLE001 - persisted explicit failure; earlier artifacts are untouched
        return _fail(store, match_id, job_id, execution, f"RENDER_FAILED: {type(exc).__name__}: {exc}",
                     recoverable=True, stage="Failed (rendering)")
    store._atomic_write_json(gj.job_dir(store, match_id, job_id) / "result.json",
                             {"ok": True, "render_id": result["render_id"], "idempotent_reuse": result["idempotent_reuse"],
                              "mode": request.mode, "output": result["provenance"]["output"],
                              "completed_attempt": execution["attempt"]})
    execution["recoverable"] = None
    execution["history"].append({"attempt": execution["attempt"], "outcome": "COMPLETED", "at": _utc_now(),
                                 "worker_pid": os.getpid()})
    gj.write_execution(store, match_id, job_id, execution)
    gj.update_job(store, match_id, job_id, status=JobStatus.COMPLETED, progress_pct=100, current_stage="Completed",
                  completed_at=_utc_now(), error_message=None)
    gj.append_event(store, match_id, job_id, "pipeline_completed", JobStatus.COMPLETED,
                    f"Video {result['render_id']} published.", {"render_id": result["render_id"]})
    return EXIT_COMPLETED


__all__ = ["MODES", "RenderRequest", "encoder_status", "list_outputs", "load_render", "overlay_for_mode",
           "render_freshness", "render_video", "resolve_proposal_overlay_map", "submit", "video_path"]

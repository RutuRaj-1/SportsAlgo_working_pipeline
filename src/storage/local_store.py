"""
SportsAlgo Local-First Filesystem Storage Service.

Manages matches, input videos, optional reference images, operator knowledge,
queued/historical pipeline jobs, append-only job events, human reviews, and
recoverable archival (.trash/) using versioned JSON manifests on the local
filesystem.

Locking model:
  Single-process reentrant locking via ``threading.RLock``. Safe for concurrent
  request threads within one Uvicorn/FastAPI worker process. Cross-process file
  locking (multi-worker uvicorn) is NOT implemented and should use ``--workers 1``.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

from pydantic import BaseModel

from .fs_retry import read_bytes_with_retry, replace_with_retry

from .schemas import (
    HumanReviewRecord,
    JobEvent,
    JobManifest,
    JobStatus,
    MatchManifest,
    OperatorKnowledge,
    ReferenceAssetRecord,
    ReferenceManifest,
    SCHEMA_VERSION,
    STORAGE_FORMAT_ID,
    StoreManifest,
    VideoMetadata,
    VideoUploadEntry,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCAL_STORE_REL = Path("data") / "sportsalgo_local"

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_IMAGE_MIMES = {"image/jpeg", "image/png", "image/webp"}

ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
ALLOWED_VIDEO_MIMES = {
    "video/mp4",
    "video/quicktime",
    "video/x-msvideo",
    "video/x-matroska",
    "video/webm",
    "application/octet-stream",
}

KIT_AND_TEAM_BUCKETS = {
    "Team group photographs": "team",
    "Training bib references": "kits",
    "Jersey front photographs": "kits",
    "Jersey back photographs": "kits",
    "Shorts and kit photographs": "kits",
    "Individual player photographs": "players",
    "Face close-ups": "players",
    "Other match references": "other",
}

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{1,80}$")
_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_.-]+")

# Track active jobs executing in this live process so startup recovery
# never clobbers a live worker thread while still catching crashed restarts.
_ACTIVE_JOB_LOCK = threading.Lock()
_ACTIVE_IN_PROCESS_JOB_IDS: set[str] = set()


def register_active_job(job_id: str) -> None:
    with _ACTIVE_JOB_LOCK:
        _ACTIVE_IN_PROCESS_JOB_IDS.add(job_id)


def unregister_active_job(job_id: str) -> None:
    with _ACTIVE_JOB_LOCK:
        _ACTIVE_IN_PROCESS_JOB_IDS.discard(job_id)


def is_job_active_in_process(job_id: str) -> bool:
    with _ACTIVE_JOB_LOCK:
        return job_id in _ACTIVE_IN_PROCESS_JOB_IDS


class StorageError(Exception):
    """Base error for local storage operations."""


class StorageNotFoundError(StorageError):
    """Raised when a requested match, asset, job, or review does not exist."""


class StorageValidationError(StorageError):
    """Raised when input files, schemas, IDs, or JSON payloads are invalid."""


class StorageSecurityError(StorageError):
    """Raised on path traversal, symlink escape, or unsafe path operations."""


class StorageConflictError(StorageError):
    """Raised when an operation conflicts with existing non-overwritable state."""


def _strip_extended_drive_prefix(path: Path) -> Path:
    """D16: on Windows, ``Path.resolve()`` (CPython 3.11 ``ntpath.realpath``) can return an extended-length
    ``\\\\?\\C:\\...`` path when another process holds or is creating the file at that moment. It names the same
    location as ``C:\\...``; normalise only that drive-letter form so containment checks compare like with like.
    UNC (``\\\\?\\UNC\\``) and every other form are left untouched and still fail containment."""
    text = str(path)
    if os.name == "nt" and text.startswith("\\\\?\\") and len(text) >= 7 and text[5] == ":" and text[4].isalpha():
        return Path(text[4:])
    return path


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _utc_compact() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def resolve_storage_root(override_root: Optional[Path | str] = None) -> Path:
    """Resolve and normalize the configured local storage root directory."""
    if override_root is not None:
        p = Path(override_root)
    else:
        env_val = os.getenv("SPORTSALGO_DATA_ROOT", "").strip()
        p = Path(env_val) if env_val else (REPO_ROOT / DEFAULT_LOCAL_STORE_REL)
    if not p.is_absolute():
        p = REPO_ROOT / p
    return p.resolve()


class LocalStorageService:
    """Authoritative local filesystem persistence manager for SportsAlgo."""

    def __init__(self, root_dir: Optional[Path | str] = None) -> None:
        self.root: Path = resolve_storage_root(root_dir)
        self.matches_dir: Path = self.root / "matches"
        self.trash_dir: Path = self.root / ".trash"
        self.migration_reports_dir: Path = self.root / "migration_reports"
        self.store_manifest_path: Path = self.root / "store_manifest.json"
        self._lock = threading.RLock()
        self.max_image_bytes: int = int(os.getenv("SPORTSALGO_MAX_IMAGE_MB", "20")) * 1024 * 1024
        self.max_video_bytes: int = int(os.getenv("SPORTSALGO_MAX_VIDEO_MB", "4096")) * 1024 * 1024
        self.validate_and_init()

    # ------------------------------------------------------------------
    # Initialization & Health
    # ------------------------------------------------------------------

    def validate_and_init(self) -> StoreManifest:
        """Create required root directories, verify R/W access, and validate store_manifest.json."""
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            self.matches_dir.mkdir(parents=True, exist_ok=True)
            self.trash_dir.mkdir(parents=True, exist_ok=True)
            self.migration_reports_dir.mkdir(parents=True, exist_ok=True)

            # Canary R/W verification
            canary = self.root / f".rw_probe_{uuid.uuid4().hex[:8]}.tmp"
            canary.write_text("ok", encoding="utf-8")
            if canary.read_text(encoding="utf-8") != "ok":
                raise StorageError("Local storage root failed read/write check.")
            canary.unlink()

            now = _utc_now()
            if self.store_manifest_path.exists():
                manifest = self._read_model(self.store_manifest_path, StoreManifest)
            else:
                manifest = StoreManifest(
                    schema_version=SCHEMA_VERSION,
                    storage_format=STORAGE_FORMAT_ID,
                    created_at=now,
                    updated_at=now,
                )
                self._atomic_write_model(self.store_manifest_path, manifest)

            self.recover_interrupted_jobs(job_types={"input_analysis", "cv_pipeline"})
            return manifest

    def get_health_info(self) -> Dict[str, Any]:
        """Return non-sensitive storage readiness diagnostics for /health and capabilities."""
        try:
            with self._lock:
                self.validate_and_init()
                rel_display = self.get_public_root_label()
                match_count = len(self._iter_match_dirs())
                return {
                    "storage_ready": True,
                    "storage_backend": "local_filesystem",
                    "storage_format": STORAGE_FORMAT_ID,
                    "schema_version": SCHEMA_VERSION,
                    "locking_model": "single_process_threading_rlock",
                    "storage_location": rel_display,
                    "match_workspaces": match_count,
                }
        except Exception as exc:
            return {
                "storage_ready": False,
                "storage_backend": "local_filesystem",
                "storage_format": STORAGE_FORMAT_ID,
                "error": str(exc),
            }

    def get_public_root_label(self) -> str:
        """Return relative display path if under REPO_ROOT, avoiding host username leaks."""
        try:
            return str(self.root.relative_to(REPO_ROOT)).replace("\\", "/")
        except ValueError:
            return f"<configured_store:{self.root.name}>"

    # ------------------------------------------------------------------
    # Safety & Atomic File Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def validate_identifier(value: str, label: str = "identifier") -> str:
        if not value or not _SAFE_ID_RE.match(value):
            raise StorageValidationError(
                f"Invalid {label} '{value}'. Must match ^[a-zA-Z0-9][a-zA-Z0-9_-]{{1,80}}$."
            )
        return value

    @staticmethod
    def sanitize_filename(filename: Optional[str], fallback: str = "file") -> str:
        base = Path(filename or fallback).name
        if not base or base in {".", ".."}:
            base = fallback
        cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
        if not cleaned:
            cleaned = fallback
        return cleaned[:160]

    def safe_resolve(self, relative_path: str | Path) -> Path:
        """Resolve a store-relative path safely inside ``self.root`` without symlink escape."""
        rel = Path(relative_path)
        if not str(relative_path) or rel.is_absolute():
            raise StorageSecurityError("Absolute or empty storage paths are forbidden.")
        if ".." in rel.parts:
            raise StorageSecurityError("Path traversal segments ('..') are forbidden.")

        candidate = self.root / rel
        # Inspect each existing parent/target for symlinks before full resolution
        check = self.root
        for part in rel.parts:
            check = check / part
            if check.exists() and check.is_symlink():
                target_resolved = check.resolve()
                try:
                    target_resolved.relative_to(self.root)
                except ValueError as exc:
                    raise StorageSecurityError("Symlink escapes local storage root.") from exc

        resolved = _strip_extended_drive_prefix(candidate.resolve())
        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise StorageSecurityError("Resolved path escapes local storage root.") from exc
        return resolved

    def _to_store_rel(self, path: Path) -> str:
        resolved = path.resolve()
        try:
            return str(resolved.relative_to(self.root)).replace("\\", "/")
        except ValueError as exc:
            raise StorageSecurityError("Target path resides outside storage root.") from exc

    def _atomic_write_text(self, target_path: Path, text: str) -> None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(target_path.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
            replace_with_retry(str(tmp_path), str(target_path))  # D16: Windows sharing violations
        except Exception:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            raise

    def _atomic_write_json(self, target_path: Path, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload, indent=2, ensure_ascii=False)
        # Validate JSON roundtrip strictly before swapping target file
        json.loads(raw)
        self._atomic_write_text(target_path, raw + "\n")

    def _atomic_write_model(self, target_path: Path, model: BaseModel) -> None:
        data = model.model_dump(mode="json")
        # Re-validate via Pydantic roundtrip before atomic write
        type(model).model_validate(data)
        self._atomic_write_json(target_path, data)

    def _read_model(self, path: Path, model_cls: type[BaseModel]) -> Any:
        if not path.is_file():
            raise StorageNotFoundError(f"Missing manifest: {path.name}")
        try:
            raw_text = read_bytes_with_retry(path).decode("utf-8")
            parsed = json.loads(raw_text)
            return model_cls.model_validate(parsed)
        except json.JSONDecodeError as exc:
            raise StorageValidationError(f"Corrupted JSON in {path.name}: {exc}") from exc
        except Exception as exc:
            raise StorageValidationError(f"Schema validation error in {path.name}: {exc}") from exc

    def _touch_store_manifest(self) -> None:
        if self.store_manifest_path.exists():
            try:
                sm = self._read_model(self.store_manifest_path, StoreManifest)
                sm.updated_at = _utc_now()
                self._atomic_write_model(self.store_manifest_path, sm)
            except Exception:
                pass

    def _match_dir(self, match_id: str) -> Path:
        clean_id = self.validate_identifier(match_id, "match_id")
        return self.safe_resolve(Path("matches") / clean_id)

    def _ensure_match_workspace_dirs(self, match_dir: Path) -> None:
        for rel in (
            Path("input/video"),
            Path("input/supplementary"),
            Path("references/team_a"),
            Path("references/team_b"),
            Path("references/kits"),
            Path("references/players"),
            Path("references/other"),
            Path("knowledge"),
            Path("preprocessing/runs"),
            Path("jobs"),
            Path("outputs"),
            Path("reviews"),
        ):
            (match_dir / rel).mkdir(parents=True, exist_ok=True)

    def _iter_match_dirs(self) -> List[Path]:
        if not self.matches_dir.exists():
            return []
        return sorted(
            [p for p in self.matches_dir.iterdir() if p.is_dir() and (p / "match.json").is_file()],
            key=lambda p: p.name,
        )

    # ------------------------------------------------------------------
    # Match Operations
    # ------------------------------------------------------------------

    def create_match(
        self,
        *,
        name: str,
        match_date: Optional[str],
        venue: Optional[str],
        team_a: str,
        team_b: str,
        competition_format: str,
        player_identification_conditions: str,
        jersey_number_visibility: Optional[str] = None,
        roster_available: bool = False,
        has_reference_images: bool = False,
        match_id: Optional[str] = None,
        status: str = "created",
        created_at: Optional[str] = None,
    ) -> MatchManifest:
        with self._lock:
            m_id = self.validate_identifier(match_id or f"match_{uuid.uuid4().hex[:8]}", "match_id")
            match_dir = self._match_dir(m_id)
            if (match_dir / "match.json").exists():
                raise StorageConflictError(f"Match '{m_id}' already exists.")

            now = _utc_now()
            c_ts = created_at or now
            self._ensure_match_workspace_dirs(match_dir)

            manifest = MatchManifest(
                match_id=m_id,
                name=name,
                match_date=match_date,
                venue=venue,
                team_a=team_a,
                team_b=team_b,
                competition_format=competition_format,
                player_identification_conditions=player_identification_conditions,
                jersey_number_visibility=jersey_number_visibility,
                roster_available=bool(roster_available),
                has_reference_images=bool(has_reference_images),
                status=status,
                created_at=c_ts,
                updated_at=now,
            )
            self._atomic_write_model(match_dir / "match.json", manifest)

            ref_manifest = ReferenceManifest(match_id=m_id, updated_at=now, assets=[])
            self._atomic_write_model(match_dir / "references" / "manifest.json", ref_manifest)

            self._sync_operator_knowledge_unlocked(m_id, manifest, ref_manifest)
            self._touch_store_manifest()
            return manifest

    def get_match(self, match_id: str) -> MatchManifest:
        with self._lock:
            match_dir = self._match_dir(match_id)
            if not (match_dir / "match.json").is_file():
                raise StorageNotFoundError(f"Match not found: {match_id}")
            return self._read_model(match_dir / "match.json", MatchManifest)

    def get_match_enriched(self, match_id: str) -> Dict[str, Any]:
        with self._lock:
            manifest = self.get_match(match_id)
            return self._enrich_match_dict_unlocked(manifest)

    def list_matches(
        self,
        *,
        competition_format: Optional[str] = None,
        identification_conditions: Optional[str] = None,
        status: Optional[str] = None,
        search: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            results: List[Dict[str, Any]] = []
            q = search.strip().lower() if search else None
            for match_dir in self._iter_match_dirs():
                manifest = self._read_model(match_dir / "match.json", MatchManifest)
                if competition_format and competition_format != "All":
                    if manifest.competition_format != competition_format:
                        continue
                if identification_conditions and identification_conditions != "All":
                    if manifest.player_identification_conditions != identification_conditions:
                        continue
                if status and status != "All":
                    if manifest.status != status:
                        continue
                if q:
                    hay = f"{manifest.name} {manifest.team_a} {manifest.team_b}".lower()
                    if q not in hay:
                        continue
                results.append(self._enrich_match_dict_unlocked(manifest))
            results.sort(key=lambda item: item.get("created_at") or "", reverse=True)
            return results

    def update_match(self, match_id: str, **updates: Any) -> MatchManifest:
        with self._lock:
            match_dir = self._match_dir(match_id)
            manifest = self.get_match(match_id)
            data = manifest.model_dump()
            for k, v in updates.items():
                if k in data and k != "match_id":
                    data[k] = v
            data["updated_at"] = _utc_now()
            updated = MatchManifest.model_validate(data)
            self._atomic_write_model(match_dir / "match.json", updated)

            ref_manifest = self._read_ref_manifest_unlocked(match_id)
            self._sync_operator_knowledge_unlocked(match_id, updated, ref_manifest)

            context_fields = {
                "name",
                "match_date",
                "venue",
                "team_a",
                "team_b",
                "competition_format",
                "player_identification_conditions",
                "jersey_number_visibility",
                "roster_available",
                "has_reference_images",
                "video_uploaded",
                "video_filename",
            }
            if any(k in context_fields for k in updates):
                self._mark_preprocessing_stale_unlocked(
                    match_id, "Match metadata or input asset state changed"
                )

            self._touch_store_manifest()
            return updated

    def archive_match(self, match_id: str) -> str:
        """Move match workspace into .trash/ without permanently destroying uploaded assets."""
        with self._lock:
            match_dir = self._match_dir(match_id)
            if not (match_dir / "match.json").is_file():
                raise StorageNotFoundError(f"Match not found: {match_id}")
            self.trash_dir.mkdir(parents=True, exist_ok=True)
            dest = self.trash_dir / f"{match_id}_{_utc_compact()}_{uuid.uuid4().hex[:6]}"
            shutil.move(str(match_dir), str(dest))
            self._touch_store_manifest()
            return self._to_store_rel(dest)

    def _enrich_match_dict_unlocked(self, manifest: MatchManifest) -> Dict[str, Any]:
        data = manifest.model_dump(mode="json")
        # Maintain API compatibility aliases expected by tests & frontend
        data["roster_available"] = 1 if manifest.roster_available else 0
        data["has_reference_images"] = 1 if manifest.has_reference_images else 0
        data["video_uploaded"] = 1 if manifest.video_uploaded else 0

        refs = self._read_ref_manifest_unlocked(manifest.match_id)
        data["reference_images_count"] = len(refs.assets)
        if refs.assets and not manifest.has_reference_images:
            data["has_reference_images"] = 1

        jobs = self._list_jobs_unlocked(manifest.match_id)
        data["jobs_count"] = len(jobs)

        video_meta = self.get_video_metadata(manifest.match_id)
        if video_meta is not None:
            data["video_path"] = video_meta.relative_path
            data["video_filename"] = video_meta.original_filename
            data["video_duration_s"] = video_meta.duration_s
            data["video_fps"] = video_meta.fps
            data["video_frames"] = video_meta.frame_count
            try:
                vp = self.safe_resolve(video_meta.relative_path)
                data["video_size_mb"] = (
                    round(vp.stat().st_size / (1024 * 1024), 2) if vp.is_file() else None
                )
            except StorageError:
                data["video_size_mb"] = None
        else:
            data["video_path"] = None
            data["video_duration_s"] = None
            data["video_fps"] = None
            data["video_frames"] = None
            data["video_size_mb"] = None

        return data

    # ------------------------------------------------------------------
    # Video Persistence & Probing
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_image_bytes(content: bytes, filename: Optional[str], mime_type: Optional[str]) -> str:
        if not content:
            raise StorageValidationError("Uploaded reference image is empty.")
        ext = Path(filename or "").suffix.lower()

        is_jpeg = content.startswith(b"\xff\xd8\xff")
        is_png = content.startswith(b"\x89PNG\r\n\x1a\n")
        is_webp = len(content) >= 12 and content[:4] == b"RIFF" and content[8:12] == b"WEBP"

        if not (is_jpeg or is_png or is_webp):
            raise StorageValidationError(
                "Invalid image content. File signature must be genuine JPEG, PNG, or WebP."
            )

        if ext and ext not in ALLOWED_IMAGE_EXTS:
            raise StorageValidationError(
                f"Unsupported image file extension '{ext}'. Allowed: JPEG, PNG, WebP."
            )
        if mime_type and mime_type not in ALLOWED_IMAGE_MIMES:
            # Allow mismatched browser application/octet-stream only if signature passed? No, reject script/html types
            if mime_type != "application/octet-stream":
                raise StorageValidationError(
                    f"Unsupported image MIME type '{mime_type}'. Allowed: JPEG, PNG, WebP."
                )

        if is_png:
            return ".png"
        if is_webp:
            return ".webp"
        return ".jpg"

    @staticmethod
    def _validate_video_header(header: bytes, filename: Optional[str], mime_type: Optional[str]) -> str:
        if not header:
            raise StorageValidationError("Uploaded video file is empty.")
        ext = Path(filename or "").suffix.lower()
        if ext not in ALLOWED_VIDEO_EXTS:
            raise StorageValidationError(
                f"Unsupported video extension '{ext}'. Allowed: .mp4, .mov, .avi, .mkv, .webm."
            )
        if mime_type and mime_type not in ALLOWED_VIDEO_MIMES:
            raise StorageValidationError(
                f"Unsupported video MIME type '{mime_type}'."
            )

        # Reject obvious executables, HTML, scripts
        if header.startswith(b"MZ") or header.startswith(b"\x7fELF") or header.lstrip().startswith((b"<html", b"<!DOCTYPE", b"<script", b"#!")):
            raise StorageValidationError("Executable or text/script payload rejected for video upload.")

        is_iso_bmff = b"ftyp" in header[:32] or header[4:8] in {b"moov", b"mdat", b"free", b"wide"}
        is_ebml = header.startswith(b"\x1a\x45\xdf\xa3")
        is_avi = len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"AVI "

        if not (is_iso_bmff or is_ebml or is_avi):
            raise StorageValidationError(
                "Invalid video file signature. Expected MP4, MOV, MKV, WebM, or AVI container header."
            )
        return ext

    @staticmethod
    def _probe_video_file(video_path: Path) -> Dict[str, Any]:
        """Probe video dimensions/FPS/duration if cv2 can open it; otherwise null."""
        result: Dict[str, Any] = {
            "duration_s": None,
            "frame_count": None,
            "fps": None,
            "width": None,
            "height": None,
            "probing_status": "unavailable",
            "probing_error": None,
        }
        try:
            import cv2  # local optional import

            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                result["probing_status"] = "failed"
                result["probing_error"] = "OpenCV VideoCapture could not open container."
                return result
            try:
                frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                result["frame_count"] = frames if frames > 0 else None
                result["fps"] = round(fps, 4) if fps > 0 else None
                result["width"] = width if width > 0 else None
                result["height"] = height if height > 0 else None
                if frames > 0 and fps > 0:
                    result["duration_s"] = round(frames / fps, 2)
                result["probing_status"] = (
                    "probed"
                    if (result["frame_count"] or result["width"] or result["fps"])
                    else "partial_metadata"
                )
            finally:
                cap.release()
        except Exception as exc:
            result["probing_status"] = "failed"
            result["probing_error"] = str(exc)
        return result

    def save_uploaded_video_stream(
        self,
        match_id: str,
        *,
        stream: BinaryIO,
        original_filename: str,
        mime_type: Optional[str] = None,
    ) -> VideoMetadata:
        """Stream a video upload in chunks directly to input/video/ without RAM buffering."""
        with self._lock:
            manifest = self.get_match(match_id)
            match_dir = self._match_dir(match_id)
            video_dir = match_dir / "input" / "video"
            video_dir.mkdir(parents=True, exist_ok=True)

            safe_orig = self.sanitize_filename(original_filename or "input.mp4", "input.mp4")
            ext = Path(safe_orig).suffix.lower() or ".mp4"

            # Read first chunk to inspect header before allocating persistent target name
            first_chunk = stream.read(1024 * 1024)
            self._validate_video_header(first_chunk, safe_orig, mime_type)

            # Never overwrite existing video files on disk
            default_target = video_dir / f"original_video{ext}"
            if default_target.exists():
                stored_name = f"upload_{_utc_compact()}_{uuid.uuid4().hex[:6]}{ext}"
            else:
                stored_name = f"original_video{ext}"
            dest_path = video_dir / stored_name

            fd, tmp_name = tempfile.mkstemp(prefix=".vid_", suffix=ext, dir=str(video_dir))
            tmp_path = Path(tmp_name)
            hasher = hashlib.sha256()
            total_bytes = 0
            try:
                with os.fdopen(fd, "wb") as fh:
                    chunk = first_chunk
                    while chunk:
                        total_bytes += len(chunk)
                        if total_bytes > self.max_video_bytes:
                            raise StorageValidationError(
                                f"Video exceeds maximum allowed size of "
                                f"{self.max_video_bytes // (1024 * 1024)} MB."
                            )
                        hasher.update(chunk)
                        fh.write(chunk)
                        chunk = stream.read(1024 * 1024)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(str(tmp_path), str(dest_path))
            except Exception:
                try:
                    if tmp_path.exists():
                        tmp_path.unlink()
                except OSError:
                    pass
                raise

            probe = self._probe_video_file(dest_path)
            now = _utc_now()
            rel_path = self._to_store_rel(dest_path)

            existing_meta = self.get_video_metadata(match_id)
            prev_uploads: List[VideoUploadEntry] = []
            if existing_meta is not None:
                prev_uploads.extend(existing_meta.previous_uploads)
                prev_uploads.append(
                    VideoUploadEntry(
                        original_filename=existing_meta.original_filename,
                        stored_filename=existing_meta.stored_filename,
                        relative_path=existing_meta.relative_path,
                        mime_type=existing_meta.mime_type,
                        file_size_bytes=existing_meta.file_size_bytes,
                        sha256=existing_meta.sha256,
                        uploaded_at=existing_meta.uploaded_at,
                    )
                )

            video_meta = VideoMetadata(
                match_id=match_id,
                original_filename=safe_orig,
                stored_filename=stored_name,
                relative_path=rel_path,
                mime_type=mime_type,
                file_size_bytes=total_bytes,
                sha256=hasher.hexdigest(),
                duration_s=probe["duration_s"],
                frame_count=probe["frame_count"],
                fps=probe["fps"],
                width=probe["width"],
                height=probe["height"],
                uploaded_at=now,
                probing_status=probe["probing_status"],
                probing_error=probe["probing_error"],
                previous_uploads=prev_uploads,
            )
            self._atomic_write_model(video_dir / "video_metadata.json", video_meta)

            new_status = "ready" if manifest.status in {"created", "ready"} else manifest.status
            self.update_match(
                match_id,
                video_uploaded=True,
                video_filename=safe_orig,
                status=new_status,
            )
            self._mark_preprocessing_stale_unlocked(
                match_id, f"Video uploaded/replaced ({safe_orig})"
            )
            return video_meta

    def copy_existing_video_for_migration(
        self,
        match_id: str,
        *,
        source_path: Path,
        original_filename: Optional[str] = None,
        mime_type: Optional[str] = "video/mp4",
        uploaded_at: Optional[str] = None,
    ) -> VideoMetadata:
        """Copy and checksum-verify an existing local video file into the match input workspace."""
        if not source_path.is_file():
            raise StorageNotFoundError(f"Source video file not found: {source_path}")
        with open(source_path, "rb") as fh:
            meta = self.save_uploaded_video_stream(
                match_id,
                stream=fh,
                original_filename=original_filename or source_path.name,
                mime_type=mime_type,
            )
        src_sha = self._sha256_file(source_path)
        if src_sha != meta.sha256:
            raise StorageValidationError(
                f"Checksum mismatch copying video {source_path.name}: {src_sha} != {meta.sha256}"
            )
        if uploaded_at:
            match_dir = self._match_dir(match_id)
            meta.uploaded_at = uploaded_at
            self._atomic_write_model(match_dir / "input" / "video" / "video_metadata.json", meta)
        return meta

    def get_video_metadata(self, match_id: str) -> Optional[VideoMetadata]:
        with self._lock:
            match_dir = self._match_dir(match_id)
            meta_path = match_dir / "input" / "video" / "video_metadata.json"
            if not meta_path.is_file():
                return None
            return self._read_model(meta_path, VideoMetadata)

    def get_match_video_abs_path(self, match_id: str) -> Optional[Path]:
        with self._lock:
            meta = self.get_video_metadata(match_id)
            if not meta:
                return None
            p = self.safe_resolve(meta.relative_path)
            return p if p.is_file() else None

    @staticmethod
    def _sha256_file(path: Path) -> str:
        hasher = hashlib.sha256()
        with open(path, "rb") as fh:
            while True:
                buf = fh.read(1024 * 1024)
                if not buf:
                    break
                hasher.update(buf)
        return hasher.hexdigest()

    # ------------------------------------------------------------------
    # Reference Images & Manifest
    # ------------------------------------------------------------------

    def _read_ref_manifest_unlocked(self, match_id: str) -> ReferenceManifest:
        match_dir = self._match_dir(match_id)
        path = match_dir / "references" / "manifest.json"
        if not path.is_file():
            return ReferenceManifest(match_id=match_id, updated_at=_utc_now(), assets=[])
        return self._read_model(path, ReferenceManifest)

    @staticmethod
    def _resolve_ref_bucket(category: str, team: Optional[str], match: MatchManifest) -> str:
        base = KIT_AND_TEAM_BUCKETS.get(category, "other")
        if base == "team":
            if team and team == match.team_a:
                return "team_a"
            if team and team == match.team_b:
                return "team_b"
            return "kits"
        return base

    def save_reference_image(
        self,
        match_id: str,
        *,
        content: bytes,
        original_filename: str,
        category: str,
        team: Optional[str] = None,
        player_name: Optional[str] = None,
        jersey_number: Optional[str] = None,
        description: Optional[str] = None,
        tags: Optional[str] = None,
        mime_type: Optional[str] = None,
        asset_id: Optional[str] = None,
        uploaded_at: Optional[str] = None,
    ) -> ReferenceAssetRecord:
        with self._lock:
            match = self.get_match(match_id)
            if len(content) > self.max_image_bytes:
                raise StorageValidationError(
                    f"Image exceeds maximum permitted size of {self.max_image_bytes // (1024 * 1024)} MB."
                )

            safe_ext = self._validate_image_bytes(content, original_filename, mime_type)
            a_id = self.validate_identifier(asset_id or f"img_{uuid.uuid4().hex[:10]}", "asset_id")
            safe_orig = self.sanitize_filename(original_filename or f"{a_id}{safe_ext}", f"{a_id}{safe_ext}")
            safe_stem = Path(safe_orig).stem[:60] or a_id
            stored_name = f"{a_id}_{safe_stem}{safe_ext}"

            bucket = self._resolve_ref_bucket(category, team, match)
            match_dir = self._match_dir(match_id)
            dest_dir = match_dir / "references" / bucket
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_path = dest_dir / stored_name

            fd, tmp_name = tempfile.mkstemp(prefix=".img_", suffix=safe_ext, dir=str(dest_dir))
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(content)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(str(tmp_path), str(dest_path))
            except Exception:
                try:
                    if tmp_path.exists():
                        tmp_path.unlink()
                except OSError:
                    pass
                raise

            sha256 = hashlib.sha256(content).hexdigest()
            now = uploaded_at or _utc_now()
            rel_path = self._to_store_rel(dest_path)

            record = ReferenceAssetRecord(
                asset_id=a_id,
                match_id=match_id,
                original_filename=safe_orig,
                stored_filename=stored_name,
                relative_path=rel_path,
                category=category,
                bucket=bucket,
                team=team,
                player_name=player_name,
                jersey_number=jersey_number,
                description=description,
                tags=tags,
                mime_type=mime_type or ("image/png" if safe_ext == ".png" else "image/webp" if safe_ext == ".webp" else "image/jpeg"),
                file_size_bytes=len(content),
                sha256=sha256,
                uploaded_at=now,
            )

            ref_manifest = self._read_ref_manifest_unlocked(match_id)
            if any(a.asset_id == a_id for a in ref_manifest.assets):
                raise StorageConflictError(f"Reference asset '{a_id}' already exists.")
            ref_manifest.assets.insert(0, record)
            ref_manifest.updated_at = _utc_now()
            self._atomic_write_model(match_dir / "references" / "manifest.json", ref_manifest)

            self.update_match(match_id, has_reference_images=True)
            self._mark_preprocessing_stale_unlocked(
                match_id, f"Reference asset added ({a_id})"
            )
            return record

    def _to_api_ref_dict(self, asset: ReferenceAssetRecord) -> Dict[str, Any]:
        return {
            "image_id": asset.asset_id,
            "asset_id": asset.asset_id,
            "match_id": asset.match_id,
            "team": asset.team or "Unassigned",
            "category": asset.category,
            "bucket": asset.bucket,
            "player_name": asset.player_name,
            "jersey_number": asset.jersey_number,
            "description": asset.description,
            "tags": asset.tags,
            "file_path": asset.relative_path,
            "file_name": asset.original_filename,
            "filename": asset.original_filename,
            "stored_filename": asset.stored_filename,
            "file_size_bytes": asset.file_size_bytes,
            "file_size_kb": round(asset.file_size_bytes / 1024, 1),
            "sha256": asset.sha256,
            "mime_type": asset.mime_type,
            "created_at": asset.uploaded_at,
        }

    def list_reference_images(
        self,
        match_id: str,
        *,
        category: Optional[str] = None,
        team: Optional[str] = None,
        search: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            self.get_match(match_id)
            manifest = self._read_ref_manifest_unlocked(match_id)
            q = search.strip().lower() if search else None
            out: List[Dict[str, Any]] = []
            for asset in manifest.assets:
                if category and category != "All" and asset.category != category:
                    continue
                if team and team != "All" and (asset.team or "") != team:
                    continue
                if q:
                    hay = " ".join(
                        [
                            asset.original_filename or "",
                            asset.player_name or "",
                            asset.jersey_number or "",
                            asset.description or "",
                            asset.tags or "",
                            asset.category or "",
                        ]
                    ).lower()
                    if q not in hay:
                        continue
                out.append(self._to_api_ref_dict(asset))
            out.sort(key=lambda r: r.get("created_at") or "", reverse=True)
            return out

    def list_team_reference_images(self, team_name: str) -> List[Dict[str, Any]]:
        with self._lock:
            out: List[Dict[str, Any]] = []
            for match_dir in self._iter_match_dirs():
                m_id = match_dir.name
                manifest = self._read_ref_manifest_unlocked(m_id)
                for asset in manifest.assets:
                    if asset.team == team_name:
                        out.append(self._to_api_ref_dict(asset))
            out.sort(key=lambda r: r.get("created_at") or "", reverse=True)
            return out

    def get_reference_image(self, image_id: str, match_id: Optional[str] = None) -> Tuple[ReferenceAssetRecord, Path]:
        clean_id = self.validate_identifier(image_id, "image_id")
        with self._lock:
            search_dirs = [self._match_dir(match_id)] if match_id else self._iter_match_dirs()
            for m_dir in search_dirs:
                if not (m_dir / "match.json").is_file():
                    continue
                manifest = self._read_ref_manifest_unlocked(m_dir.name)
                for asset in manifest.assets:
                    if asset.asset_id == clean_id:
                        resolved = self.safe_resolve(asset.relative_path)
                        return asset, resolved
            raise StorageNotFoundError(f"Reference image not found: {image_id}")

    def delete_reference_image(self, image_id: str, match_id: Optional[str] = None) -> Dict[str, Any]:
        """Archive user-uploaded reference image into .trash/ and remove it from active manifest."""
        with self._lock:
            asset, resolved_file = self.get_reference_image(image_id, match_id=match_id)
            m_id = asset.match_id
            match_dir = self._match_dir(m_id)
            manifest = self._read_ref_manifest_unlocked(m_id)

            manifest.assets = [a for a in manifest.assets if a.asset_id != asset.asset_id]
            manifest.updated_at = _utc_now()
            self._atomic_write_model(match_dir / "references" / "manifest.json", manifest)

            # Move file cleanly into .trash/ instead of permanent destruction
            archived_rel: Optional[str] = None
            if resolved_file.exists():
                self.trash_dir.mkdir(parents=True, exist_ok=True)
                trash_dest = self.trash_dir / f"{m_id}_{asset.asset_id}_{_utc_compact()}_{resolved_file.name}"
                shutil.move(str(resolved_file), str(trash_dest))
                archived_rel = self._to_store_rel(trash_dest)

            self.update_match(m_id, has_reference_images=len(manifest.assets) > 0)
            self._mark_preprocessing_stale_unlocked(
                m_id, f"Reference asset archived ({asset.asset_id})"
            )
            return {
                "ok": True,
                "image_id": asset.asset_id,
                "archived_to": archived_rel,
                "message": "Reference image removed from match library and archived in .trash.",
            }

    # ------------------------------------------------------------------
    # Operator Knowledge Persistence
    # ------------------------------------------------------------------

    def _sync_operator_knowledge_unlocked(
        self,
        match_id: str,
        match: MatchManifest,
        ref_manifest: ReferenceManifest,
    ) -> OperatorKnowledge:
        match_dir = self._match_dir(match_id)
        k_path = match_dir / "knowledge" / "operator_knowledge.json"
        existing_notes: Optional[str] = None
        existing_roster: Optional[List[Dict[str, Any]]] = None
        if k_path.is_file():
            try:
                old = self._read_model(k_path, OperatorKnowledge)
                existing_notes = old.operator_notes
                existing_roster = old.roster
            except Exception:
                pass

        kit_refs: List[Dict[str, Any]] = []
        bib_refs: List[Dict[str, Any]] = []
        players: List[Dict[str, Any]] = []
        jersey_map: Dict[str, Any] = {}

        for asset in ref_manifest.assets:
            summary = {
                "asset_id": asset.asset_id,
                "team": asset.team,
                "category": asset.category,
                "relative_path": asset.relative_path,
                "description": asset.description,
            }
            if "bib" in asset.category.lower():
                bib_refs.append(summary)
            elif asset.category in {
                "Team group photographs",
                "Jersey front photographs",
                "Jersey back photographs",
                "Shorts and kit photographs",
            }:
                kit_refs.append(summary)
            if asset.player_name or asset.jersey_number:
                players.append(
                    {
                        "asset_id": asset.asset_id,
                        "player_name": asset.player_name,
                        "jersey_number": asset.jersey_number,
                        "team": asset.team,
                        "category": asset.category,
                        "relative_path": asset.relative_path,
                    }
                )
            if asset.jersey_number:
                key = f"{asset.team or 'Unassigned'}#{asset.jersey_number}"
                jersey_map[key] = {
                    "player_name": asset.player_name,
                    "team": asset.team,
                    "jersey_number": asset.jersey_number,
                    "asset_id": asset.asset_id,
                }

        knowledge = OperatorKnowledge(
            match_id=match_id,
            updated_at=_utc_now(),
            identification_conditions=match.player_identification_conditions,
            jersey_number_visibility=match.jersey_number_visibility,
            roster_available=match.roster_available,
            teams={
                "team_a": {"name": match.team_a},
                "team_b": {"name": match.team_b},
            },
            kit_references=kit_refs,
            bib_references=bib_refs,
            players=players,
            jersey_numbers=jersey_map,
            roster=existing_roster,
            operator_notes=existing_notes,
        )
        self._atomic_write_model(k_path, knowledge)
        return knowledge

    def save_operator_knowledge(
        self,
        match_id: str,
        *,
        operator_notes: Optional[str] = None,
        roster: Optional[List[Dict[str, Any]]] = None,
    ) -> OperatorKnowledge:
        with self._lock:
            match = self.get_match(match_id)
            match_dir = self._match_dir(match_id)
            k_path = match_dir / "knowledge" / "operator_knowledge.json"
            if k_path.is_file():
                current = self._read_model(k_path, OperatorKnowledge)
            else:
                refs = self._read_ref_manifest_unlocked(match_id)
                current = self._sync_operator_knowledge_unlocked(match_id, match, refs)

            if operator_notes is not None:
                current.operator_notes = operator_notes
            if roster is not None:
                current.roster = roster
                if len(roster) > 0 and not match.roster_available:
                    self.update_match(match_id, roster_available=True)
            current.updated_at = _utc_now()
            self._atomic_write_model(k_path, current)
            self._mark_preprocessing_stale_unlocked(match_id, "Operator knowledge updated")
            return current

    def get_operator_knowledge(self, match_id: str) -> OperatorKnowledge:
        with self._lock:
            match = self.get_match(match_id)
            match_dir = self._match_dir(match_id)
            k_path = match_dir / "knowledge" / "operator_knowledge.json"
            if not k_path.is_file():
                refs = self._read_ref_manifest_unlocked(match_id)
                return self._sync_operator_knowledge_unlocked(match_id, match, refs)
            return self._read_model(k_path, OperatorKnowledge)

    # ------------------------------------------------------------------
    # Jobs, Append-Only Events & Logs
    # ------------------------------------------------------------------

    def create_job(
        self,
        match_id: str,
        *,
        pipeline_id: str,
        pipeline_name: str,
        configuration: Dict[str, Any],
        job_id: Optional[str] = None,
        job_type: str = "cv_pipeline",
        status: JobStatus = JobStatus.QUEUED,
        current_stage: str = "Queued for Worker Execution",
        created_at: Optional[str] = None,
        started_at: Optional[str] = None,
        completed_at: Optional[str] = None,
        error_message: Optional[str] = None,
        progress_pct: Optional[int] = 0,
    ) -> JobManifest:
        with self._lock:
            match = self.get_match(match_id)
            match_dir = self._match_dir(match_id)
            j_id = self.validate_identifier(job_id or f"job_{uuid.uuid4().hex[:8]}", "job_id")
            job_dir = match_dir / "jobs" / j_id
            if (job_dir / "job.json").exists():
                raise StorageConflictError(f"Job '{j_id}' already exists.")

            (job_dir / "logs").mkdir(parents=True, exist_ok=True)
            (job_dir / "artifacts").mkdir(parents=True, exist_ok=True)
            out_dir = match_dir / "outputs" / j_id
            out_dir.mkdir(parents=True, exist_ok=True)

            video_meta = self.get_video_metadata(match_id)
            refs = self._read_ref_manifest_unlocked(match_id)
            input_assets = {
                "video_metadata_ref": match.video_metadata_ref,
                "video_relative_path": video_meta.relative_path if video_meta else None,
                "reference_manifest_ref": match.reference_manifest_ref,
                "reference_asset_count": len(refs.assets),
                "knowledge_ref": match.knowledge_ref,
            }

            now = _utc_now()
            c_ts = created_at or now
            s_ts = started_at or now

            job = JobManifest(
                job_id=j_id,
                match_id=match_id,
                created_at=c_ts,
                updated_at=now,
                started_at=s_ts,
                completed_at=completed_at,
                job_type=job_type,
                pipeline_id=pipeline_id,
                pipeline_name=pipeline_name,
                configuration=dict(configuration),
                input_assets=input_assets,
                status=status,
                progress_pct=progress_pct,
                current_stage=current_stage,
                error_message=error_message,
                output_dir_rel=self._to_store_rel(out_dir),
            )
            self._atomic_write_model(job_dir / "job.json", job)

            initial_event = JobEvent(
                timestamp=s_ts,
                event_type="job_created",
                status=status,
                message=f"Job {j_id} created with pipeline '{pipeline_id}' ({current_stage}).",
                details={"configuration": job.configuration},
            )
            self._append_job_event_unlocked(job_dir, initial_event)

            log_line = (
                f"[{s_ts}] Job {j_id} registered for match '{match.name}' (ID: {match_id}).\n"
                f"Pipeline: {pipeline_name}\n"
                f"Status: {status.value} ({current_stage})\n"
                f"Parameters: {json.dumps(configuration)}\n"
            )
            with open(job_dir / "logs" / "job.log", "a", encoding="utf-8") as lf:
                lf.write(log_line)

            if status == JobStatus.QUEUED:
                self.update_match(match_id, status="queued", current_pipeline=pipeline_id)
            self._touch_store_manifest()
            return job

    def update_job(self, match_id: str, job_id: str, **updates: Any) -> JobManifest:
        with self._lock:
            clean_j = self.validate_identifier(job_id, "job_id")
            job_dir = self._match_dir(match_id) / "jobs" / clean_j
            job = self._read_model(job_dir / "job.json", JobManifest)
            data = job.model_dump()
            for k, v in updates.items():
                if k in data and k not in {"job_id", "match_id"}:
                    data[k] = v
            data["updated_at"] = _utc_now()
            updated = JobManifest.model_validate(data)
            self._atomic_write_model(job_dir / "job.json", updated)
            return updated

    def append_job_event(
        self,
        match_id: str,
        job_id: str,
        *,
        event_type: str,
        status: JobStatus,
        message: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> JobEvent:
        with self._lock:
            clean_j = self.validate_identifier(job_id, "job_id")
            job_dir = self._match_dir(match_id) / "jobs" / clean_j
            if not (job_dir / "job.json").is_file():
                raise StorageNotFoundError(f"Job not found: {job_id}")
            evt = JobEvent(
                timestamp=_utc_now(),
                event_type=event_type,
                status=status,
                message=message,
                details=details,
            )
            self._append_job_event_unlocked(job_dir, evt)
            return evt

    @staticmethod
    def _append_job_event_unlocked(job_dir: Path, event: JobEvent) -> None:
        events_path = job_dir / "events.jsonl"
        line = json.dumps(event.model_dump(mode="json"), ensure_ascii=False)
        with open(events_path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def get_job_events(self, match_id: str, job_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            clean_j = self.validate_identifier(job_id, "job_id")
            job_dir = self._match_dir(match_id) / "jobs" / clean_j
            if not (job_dir / "job.json").is_file():
                raise StorageNotFoundError(f"Job not found: {job_id}")
            events_path = job_dir / "events.jsonl"
            if not events_path.is_file():
                return []
            items: List[Dict[str, Any]] = []
            for idx, line in enumerate(events_path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    items.append(JobEvent.model_validate_json(line).model_dump(mode="json"))
                except Exception as exc:
                    raise StorageValidationError(
                        f"Corrupted JSONL line {idx} in {events_path.name}: {exc}"
                    ) from exc
            return items

    def _to_api_job_dict(self, job: JobManifest, job_dir: Path) -> Dict[str, Any]:
        log_path = job_dir / "logs" / "job.log"
        logs_text = log_path.read_text(encoding="utf-8") if log_path.is_file() else None
        return {
            "job_id": job.job_id,
            "match_id": job.match_id,
            "pipeline_id": job.pipeline_id,
            "pipeline_name": job.pipeline_name,
            "status": job.status.value,
            "progress_pct": job.progress_pct,
            "current_stage": job.current_stage,
            "started_at": job.started_at,
            "completed_at": job.completed_at,
            "created_at": job.created_at,
            "updated_at": job.updated_at,
            "logs": logs_text,
            "error_message": job.error_message,
            # Legacy API returns JSON string in 'configuration'; expose dict alongside for consumers
            "configuration": json.dumps(job.configuration),
            "configuration_snapshot": job.configuration,
            "input_assets": job.input_assets,
            "output_dir_rel": job.output_dir_rel,
        }

    def _list_jobs_unlocked(self, match_id: str) -> List[Dict[str, Any]]:
        jobs_dir = self._match_dir(match_id) / "jobs"
        if not jobs_dir.is_dir():
            return []
        rows: List[Dict[str, Any]] = []
        for j_dir in jobs_dir.iterdir():
            if j_dir.is_dir() and (j_dir / "job.json").is_file():
                job = self._read_model(j_dir / "job.json", JobManifest)
                rows.append(self._to_api_job_dict(job, j_dir))
        rows.sort(key=lambda item: item.get("started_at") or item.get("created_at") or "", reverse=True)
        return rows

    def list_match_jobs(self, match_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            self.get_match(match_id)
            return self._list_jobs_unlocked(match_id)

    def get_job(self, job_id: str, match_id: Optional[str] = None) -> Dict[str, Any]:
        clean_j = self.validate_identifier(job_id, "job_id")
        with self._lock:
            search_dirs = [self._match_dir(match_id)] if match_id else self._iter_match_dirs()
            for m_dir in search_dirs:
                j_dir = m_dir / "jobs" / clean_j
                if (j_dir / "job.json").is_file():
                    job = self._read_model(j_dir / "job.json", JobManifest)
                    return self._to_api_job_dict(job, j_dir)
            raise StorageNotFoundError(f"Job not found: {job_id}")

    # ------------------------------------------------------------------
    # Human Review Persistence
    # ------------------------------------------------------------------

    def save_review(
        self,
        match_id: str,
        *,
        track_id: int,
        action: str,
        candidate_id: Optional[str] = None,
        assigned_player_id: Optional[str] = None,
        assigned_player_name: Optional[str] = None,
        confidence: float = 1.0,
        reviewer: str = "Analyst",
        notes: Optional[str] = None,
        review_id: Optional[str] = None,
        created_at: Optional[str] = None,
        job_id: Optional[str] = None,
        tracklet_id: Optional[str] = None,
    ) -> HumanReviewRecord:
        with self._lock:
            self.get_match(match_id)
            match_dir = self._match_dir(match_id)
            reviews_dir = match_dir / "reviews"
            reviews_dir.mkdir(parents=True, exist_ok=True)

            r_id = self.validate_identifier(review_id or f"rev_{uuid.uuid4().hex[:8]}", "review_id")
            if job_id is not None:
                job_id = self.validate_identifier(job_id, "job_id")
            now = _utc_now()
            c_ts = created_at or now
            resolved_player_id = candidate_id or assigned_player_id

            # Preserve 1 active record per (match_id, job_id, track_id) (Phase 6, D4: raw track IDs are only unique
            # within one CV job). Records without a job_id (pre-Phase 6 / pre-CV) form their own scope and are never
            # superseded by a job-scoped record. Superseded files are archived to .trash, never deleted.
            for existing_path in list(reviews_dir.glob("*.json")):
                try:
                    old_rec = self._read_model(existing_path, HumanReviewRecord)
                    if old_rec.track_id == track_id and old_rec.job_id == job_id and existing_path.stem != r_id:
                        self.trash_dir.mkdir(parents=True, exist_ok=True)
                        trash_dest = (
                            self.trash_dir
                            / f"{match_id}_superseded_{existing_path.stem}_{_utc_compact()}.json"
                        )
                        shutil.move(str(existing_path), str(trash_dest))
                except Exception:
                    continue

            rec = HumanReviewRecord(
                review_id=r_id,
                match_id=match_id,
                track_id=int(track_id),
                action=action,
                candidate_id=candidate_id,
                assigned_player_id=resolved_player_id,
                assigned_player_name=assigned_player_name,
                confidence=float(confidence),
                reviewer=reviewer,
                notes=notes,
                created_at=c_ts,
                updated_at=now,
                job_id=job_id,
                tracklet_id=tracklet_id,
            )
            self._atomic_write_model(reviews_dir / f"{r_id}.json", rec)
            self._touch_store_manifest()
            return rec

    def list_reviews(self, match_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            self.get_match(match_id)
            reviews_dir = self._match_dir(match_id) / "reviews"
            if not reviews_dir.is_dir():
                return []
            items: List[Dict[str, Any]] = []
            for p in reviews_dir.glob("*.json"):
                rec = self._read_model(p, HumanReviewRecord)
                items.append(rec.model_dump(mode="json"))
            items.sort(key=lambda r: r.get("created_at") or "", reverse=True)
            return items

    def list_verified_references(self, match_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            all_reviews = self.list_reviews(match_id)
            confirmed = [r for r in all_reviews if r.get("action") in {"confirm", "manual_assign"}]
            confirmed.sort(key=lambda r: r.get("created_at") or "")
            return confirmed

    # ------------------------------------------------------------------
    # Dashboard Statistics (Derived Directly From Local Manifests)
    # ------------------------------------------------------------------

    def get_dashboard_stats(self) -> Dict[str, Any]:
        with self._lock:
            matches = self.list_matches()
            total_matches = len(matches)
            uploaded_videos = sum(1 for m in matches if m.get("video_uploaded"))

            processing_jobs = 0
            completed_jobs = 0
            failed_jobs = 0
            pending_reviews = 0
            job_activities: List[Dict[str, Any]] = []
            review_activities: List[Dict[str, Any]] = []

            for m in matches:
                m_id = m["match_id"]
                for j in self._list_jobs_unlocked(m_id):
                    st = j.get("status")
                    if st in {"queued", "running"}:
                        processing_jobs += 1
                    elif st == "completed":
                        completed_jobs += 1
                    elif st == "failed":
                        failed_jobs += 1
                    job_activities.append(
                        {
                            "id": j["job_id"],
                            "type": "pipeline_job",
                            "title": j["pipeline_name"],
                            "match_id": m_id,
                            "timestamp": j.get("started_at") or j.get("created_at"),
                            "status": st,
                            "current_stage": j.get("current_stage"),
                            "progress_pct": j.get("progress_pct", 0),
                            "details": f"Job {st} ({j.get('progress_pct', 0)}%)",
                        }
                    )

                for rev in self.list_reviews(m_id):
                    if rev.get("action") == "unresolved":
                        pending_reviews += 1
                    review_activities.append(
                        {
                            "id": rev["review_id"],
                            "type": "review_action",
                            "title": f"Identity {rev['action']}",
                            "match_id": m_id,
                            "timestamp": rev.get("created_at"),
                            "status": rev["action"],
                            "current_stage": f"Tracklet #{rev['track_id']}",
                            "progress_pct": 100,
                            "details": rev.get("assigned_player_name") or "Unassigned",
                        }
                    )

            recent_activity = sorted(
                job_activities + review_activities,
                key=lambda x: x.get("timestamp") or "",
                reverse=True,
            )[:5]

            return {
                "total_matches": total_matches,
                "uploaded_videos": uploaded_videos,
                "processing_jobs": processing_jobs,
                "completed_analyses": completed_jobs,
                "completed_jobs": completed_jobs,
                "failed_jobs": failed_jobs,
                "pending_identity_reviews": pending_reviews,
                "recent_matches": matches[:5],
                "recent_activity": recent_activity,
                "storage": self.get_health_info(),
            }

    # ------------------------------------------------------------------
    # Preprocessing Persistence, Staleness & Interrupted-Job Recovery
    # ------------------------------------------------------------------

    def allocate_preprocessing_run_dir(self, match_id: str, analysis_id: str) -> Path:
        with self._lock:
            self.get_match(match_id)
            clean_a = self.validate_identifier(analysis_id, "analysis_id")
            run_dir = self._match_dir(match_id) / "preprocessing" / "runs" / clean_a
            (run_dir / "sampled_frames").mkdir(parents=True, exist_ok=True)
            (run_dir / "reference_previews").mkdir(parents=True, exist_ok=True)
            (run_dir / "logs").mkdir(parents=True, exist_ok=True)
            return run_dir

    def append_preprocessing_event(
        self, match_id: str, analysis_id: str, event: JobEvent
    ) -> None:
        with self._lock:
            clean_a = self.validate_identifier(analysis_id, "analysis_id")
            run_dir = self._match_dir(match_id) / "preprocessing" / "runs" / clean_a
            run_dir.mkdir(parents=True, exist_ok=True)
            events_path = run_dir / "events.jsonl"
            line = json.dumps(event.model_dump(mode="json"), ensure_ascii=False)
            with open(events_path, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(line + "\n")
                fh.flush()
                os.fsync(fh.fileno())

    def get_preprocessing_events(self, match_id: str, analysis_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            self.get_match(match_id)
            clean_a = self.validate_identifier(analysis_id, "analysis_id")
            events_path = (
                self._match_dir(match_id)
                / "preprocessing"
                / "runs"
                / clean_a
                / "events.jsonl"
            )
            if not events_path.is_file():
                return []
            items: List[Dict[str, Any]] = []
            for idx, line in enumerate(events_path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    items.append(JobEvent.model_validate_json(line).model_dump(mode="json"))
                except Exception as exc:
                    raise StorageValidationError(
                        f"Corrupted preprocessing event line {idx}: {exc}"
                    ) from exc
            return items

    def write_preprocessing_artifacts(
        self,
        match_id: str,
        analysis_id: str,
        *,
        artifacts: Dict[str, Dict[str, Any]],
        run_summary: Dict[str, Any],
    ) -> None:
        """Atomically persist preprocessing manifests and update preprocessing/latest.json."""
        with self._lock:
            match_dir = self._match_dir(match_id)
            clean_a = self.validate_identifier(analysis_id, "analysis_id")
            run_dir = match_dir / "preprocessing" / "runs" / clean_a
            run_dir.mkdir(parents=True, exist_ok=True)

            for filename, payload in artifacts.items():
                self._atomic_write_json(run_dir / filename, payload)

            latest_path = match_dir / "preprocessing" / "latest.json"
            existing_runs: List[Dict[str, Any]] = []
            if latest_path.is_file():
                try:
                    old_latest = json.loads(latest_path.read_text(encoding="utf-8"))
                    existing_runs = [
                        r
                        for r in old_latest.get("runs", [])
                        if r.get("analysis_id") != clean_a
                    ]
                except Exception:
                    existing_runs = []

            updated_runs = [run_summary] + existing_runs
            latest_doc = {
                "schema_version": SCHEMA_VERSION,
                "match_id": match_id,
                "latest_analysis_id": clean_a,
                "latest_created_at": run_summary.get("created_at"),
                "readiness_state": run_summary.get("readiness_state"),
                "is_stale": False,
                "stale_reasons": [],
                "stale_marked_at": None,
                "runs": updated_runs,
            }
            self._atomic_write_json(latest_path, latest_doc)
            self._touch_store_manifest()

    def _mark_preprocessing_stale_unlocked(self, match_id: str, reason: str) -> None:
        match_dir = self._match_dir(match_id)
        latest_path = match_dir / "preprocessing" / "latest.json"
        if not latest_path.is_file():
            return
        try:
            latest = json.loads(latest_path.read_text(encoding="utf-8"))
        except Exception:
            return
        now = _utc_now()
        latest["is_stale"] = True
        latest["stale_marked_at"] = now
        reasons = list(latest.get("stale_reasons") or [])
        if reason not in reasons:
            reasons.append(reason)
        latest["stale_reasons"] = reasons
        for r in latest.get("runs", []):
            r["is_stale"] = True
        self._atomic_write_json(latest_path, latest)

        latest_id = latest.get("latest_analysis_id")
        if latest_id:
            try:
                clean_a = self.validate_identifier(latest_id, "analysis_id")
                ia_path = (
                    match_dir
                    / "preprocessing"
                    / "runs"
                    / clean_a
                    / "input_analysis.json"
                )
                if ia_path.is_file():
                    ia = json.loads(ia_path.read_text(encoding="utf-8"))
                    ia["is_stale"] = True
                    ia["stale_marked_at"] = now
                    ia_reasons = list(ia.get("stale_reasons") or [])
                    if reason not in ia_reasons:
                        ia_reasons.append(reason)
                    ia["stale_reasons"] = ia_reasons
                    self._atomic_write_json(ia_path, ia)
            except Exception:
                pass

    def _evaluate_staleness_unlocked(self, match_id: str, run_doc: Dict[str, Any]) -> Dict[str, Any]:
        """Verify live input fingerprints against saved analysis snapshot as well as flags."""
        is_stale = bool(run_doc.get("is_stale", False))
        reasons = list(run_doc.get("stale_reasons") or [])

        try:
            match = self.get_match(match_id)
            v_meta = self.get_video_metadata(match_id)
            refs = self._read_ref_manifest_unlocked(match_id)
            knowledge = self.get_operator_knowledge(match_id)

            live_vid_sha = v_meta.sha256 if v_meta else None
            if live_vid_sha != run_doc.get("source_video_sha256"):
                is_stale = True
                msg = "Match video checksum differs from analyzed snapshot"
                if msg not in reasons:
                    reasons.append(msg)

            live_ref_map = {a.asset_id: a.sha256 for a in refs.assets}
            if live_ref_map != (run_doc.get("reference_checksums") or {}):
                is_stale = True
                msg = "Reference image set or checksums changed since analysis"
                if msg not in reasons:
                    reasons.append(msg)

            snap_ctx = run_doc.get("match_context_snapshot") or {}
            if snap_ctx.get("updated_at") != match.updated_at:
                for key in (
                    "name",
                    "team_a",
                    "team_b",
                    "competition_format",
                    "player_identification_conditions",
                    "jersey_number_visibility",
                    "roster_available",
                ):
                    if snap_ctx.get(key) != getattr(match, key, None):
                        is_stale = True
                        msg = "Match context changed since analysis"
                        if msg not in reasons:
                            reasons.append(msg)
                        break

            snap_know = run_doc.get("operator_knowledge_snapshot") or {}
            if snap_know.get("updated_at") and snap_know.get("updated_at") != knowledge.updated_at:
                is_stale = True
                msg = "Operator knowledge updated since analysis"
                if msg not in reasons:
                    reasons.append(msg)
        except Exception:
            pass

        run_doc["is_stale"] = is_stale
        run_doc["stale_reasons"] = reasons
        return run_doc

    def get_latest_preprocessing_summary(self, match_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            self.get_match(match_id)
            latest_path = self._match_dir(match_id) / "preprocessing" / "latest.json"
            if not latest_path.is_file():
                return None
            return json.loads(latest_path.read_text(encoding="utf-8"))

    def get_preprocessing_run(self, match_id: str, analysis_id: str) -> Dict[str, Any]:
        with self._lock:
            self.get_match(match_id)
            clean_a = self.validate_identifier(analysis_id, "analysis_id")
            run_dir = self._match_dir(match_id) / "preprocessing" / "runs" / clean_a
            ia_path = run_dir / "input_analysis.json"
            if not ia_path.is_file():
                raise StorageNotFoundError(
                    f"Input analysis '{clean_a}' not found for match '{match_id}'."
                )
            bundle = json.loads(ia_path.read_text(encoding="utf-8"))
            self._evaluate_staleness_unlocked(match_id, bundle)
            for key, fname in (
                ("context_analysis", "context_analysis.json"),
                ("reference_analysis", "reference_analysis.json"),
                ("video_analysis", "video_analysis.json"),
                ("consistency_report", "consistency_report.json"),
            ):
                fp = run_dir / fname
                if fp.is_file():
                    bundle[key] = json.loads(fp.read_text(encoding="utf-8"))
            bundle["events"] = self.get_preprocessing_events(match_id, clean_a)
            return bundle

    def list_preprocessing_runs(self, match_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            self.get_match(match_id)
            runs_dir = self._match_dir(match_id) / "preprocessing" / "runs"
            if not runs_dir.is_dir():
                return []
            out: List[Dict[str, Any]] = []
            for d in runs_dir.iterdir():
                ia_path = d / "input_analysis.json"
                if d.is_dir() and ia_path.is_file():
                    doc = json.loads(ia_path.read_text(encoding="utf-8"))
                    self._evaluate_staleness_unlocked(match_id, doc)
                    out.append(
                        {
                            "analysis_id": doc["analysis_id"],
                            "job_id": doc.get("job_id"),
                            "created_at": doc.get("created_at"),
                            "analyzer_version": doc.get("analyzer_version"),
                            "readiness_state": (doc.get("readiness") or {}).get("state"),
                            "is_stale": doc.get("is_stale", False),
                            "stale_reasons": doc.get("stale_reasons", []),
                            "warning_count": len(doc.get("warnings") or []),
                            "error_count": len(doc.get("errors") or []),
                        }
                    )
            out.sort(key=lambda item: item.get("created_at") or "", reverse=True)
            return out

    def get_preprocessing_asset_path(
        self, match_id: str, analysis_id: str, rel_subpath: str
    ) -> Path:
        with self._lock:
            clean_m = self.validate_identifier(match_id, "match_id")
            clean_a = self.validate_identifier(analysis_id, "analysis_id")
            resolved = self.safe_resolve(
                Path("matches") / clean_m / "preprocessing" / "runs" / clean_a / rel_subpath
            )
            if not resolved.is_file():
                raise StorageNotFoundError("Preprocessing artifact image not found.")
            return resolved

    def get_job_dir(self, match_id: str, job_id: str) -> Path:
        clean_j = self.validate_identifier(job_id, "job_id")
        return self._match_dir(match_id) / "jobs" / clean_j

    def get_job_output_dir(self, match_id: str, job_id: str) -> Path:
        clean_j = self.validate_identifier(job_id, "job_id")
        out_dir = self._match_dir(match_id) / "outputs" / clean_j
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    def append_job_log(self, match_id: str, job_id: str, message: str) -> None:
        with self._lock:
            job_dir = self.get_job_dir(match_id, job_id)
            log_dir = job_dir / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            line = message.rstrip("\r\n")
            with open(log_dir / "job.log", "a", encoding="utf-8") as lf:
                lf.write(line + "\n")

    def list_queued_jobs(self, job_type: str = "cv_pipeline") -> List[Dict[str, Any]]:
        queued: List[Dict[str, Any]] = []
        with self._lock:
            for match_dir in self._iter_match_dirs():
                jobs_dir = match_dir / "jobs"
                if not jobs_dir.is_dir():
                    continue
                for j_dir in jobs_dir.iterdir():
                    j_json = j_dir / "job.json"
                    if not (j_dir.is_dir() and j_json.is_file()):
                        continue
                    try:
                        job = self._read_model(j_json, JobManifest)
                    except Exception:
                        continue
                    if job.job_type == job_type and job.status == JobStatus.QUEUED:
                        queued.append(self._to_api_job_dict(job, j_dir))
        queued.sort(key=lambda item: item.get("created_at") or "")
        return queued

    def get_job_output_manifest(self, match_id: str, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            out_dir = self.get_job_output_dir(match_id, job_id)
            manifest_path = out_dir / "pipeline_manifest.json"
            if not manifest_path.is_file():
                return None
            return json.loads(manifest_path.read_text(encoding="utf-8"))

    def get_job_tracking_metrics(self, match_id: str, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            out_dir = self.get_job_output_dir(match_id, job_id)
            metrics_path = out_dir / "diagnostics" / "tracking_metrics.json"
            if not metrics_path.is_file():
                return None
            return json.loads(metrics_path.read_text(encoding="utf-8"))

    def resolve_job_output_artifact(self, match_id: str, job_id: str, relative_path: str) -> Path:
        out_dir = self.get_job_output_dir(match_id, job_id).resolve()
        candidate = (out_dir / relative_path.lstrip("/\\")).resolve()
        try:
            candidate.relative_to(out_dir)
        except ValueError as exc:
            raise StorageValidationError(f"Output artifact path escapes job output directory: {relative_path}") from exc
        if not candidate.is_file():
            raise StorageNotFoundError(f"Output artifact not found: {relative_path}")
        return candidate

    def recover_interrupted_jobs(
        self, job_types: Optional[set[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Scan job manifests at startup/reload; any job left in 'running' state without
        an active in-process worker is honestly marked as interrupted/failed.
        """
        recovered: List[Dict[str, Any]] = []
        with self._lock:
            for match_dir in self._iter_match_dirs():
                m_id = match_dir.name
                jobs_dir = match_dir / "jobs"
                if not jobs_dir.is_dir():
                    continue
                for j_dir in jobs_dir.iterdir():
                    j_json = j_dir / "job.json"
                    if not (j_dir.is_dir() and j_json.is_file()):
                        continue
                    try:
                        job = self._read_model(j_json, JobManifest)
                    except Exception:
                        continue
                    if job.status != JobStatus.RUNNING:
                        continue
                    if job_types and job.job_type not in job_types:
                        continue
                    if is_job_active_in_process(job.job_id):
                        continue

                    now = _utc_now()
                    msg = (
                        f"Job {job.job_id} ({job.job_type}) was left in 'running' state and "
                        "marked failed after application restart/interruption."
                    )
                    updated = self.update_job(
                        m_id,
                        job.job_id,
                        status=JobStatus.FAILED,
                        current_stage="Interrupted (Application Restarted)",
                        completed_at=now,
                        error_message=msg,
                    )
                    evt = JobEvent(
                        timestamp=now,
                        event_type="job_interrupted",
                        status=JobStatus.FAILED,
                        message=msg,
                        details={"previous_stage": job.current_stage},
                    )
                    self._append_job_event_unlocked(j_dir, evt)

                    analysis_id = (job.configuration or {}).get("analysis_id")
                    if analysis_id:
                        try:
                            run_dir = match_dir / "preprocessing" / "runs" / analysis_id
                            if run_dir.exists():
                                self._append_job_event_unlocked(run_dir, evt)
                        except Exception:
                            pass

                    if job.job_type == "cv_pipeline":
                        try:
                            match_m = self.get_match(m_id)
                            if match_m.status in {"running", "queued"}:
                                self.update_match(m_id, status="failed")
                        except Exception:
                            pass

                    recovered.append(
                        {"match_id": m_id, "job_id": updated.job_id, "job_type": updated.job_type}
                    )
        return recovered


_STORE_LOCK = threading.Lock()
_CACHED_ROOT: Optional[Path] = None
_CACHED_STORE: Optional[LocalStorageService] = None


def get_local_store(root_dir: Optional[Path | str] = None) -> LocalStorageService:
    """Return process-wide LocalStorageService bound to SPORTSALGO_DATA_ROOT (or override)."""
    global _CACHED_ROOT, _CACHED_STORE
    target_root = resolve_storage_root(root_dir)
    with _STORE_LOCK:
        if _CACHED_STORE is None or _CACHED_ROOT != target_root:
            _CACHED_STORE = LocalStorageService(target_root)
            _CACHED_ROOT = target_root
        return _CACHED_STORE


def reset_local_store_cache() -> None:
    """Clear singleton cache (intended for unit/integration test isolation)."""
    global _CACHED_ROOT, _CACHED_STORE
    with _STORE_LOCK:
        _CACHED_ROOT = None
        _CACHED_STORE = None

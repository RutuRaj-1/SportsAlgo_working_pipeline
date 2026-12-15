"""Match-scoped identity storage locks (Phase 3 Task 3.3, risk R2).

Lock files live at ``matches/<match_id>/locks/<name>.lock`` inside the storage root. ``match_id`` (and
``job_id`` where used) are validated with the store's identifier rule and the path is confined with
``safe_resolve``; the match must exist, so a bad identifier can never create a lock file elsewhere.

Locks and acquisition order (always outer -> inner; never acquire an outer lock while holding an inner one):

1. ``identity_generation_lock(match)``  - one identity generation per match (job artifacts, evidence, crops,
   reference index, candidates). Non-blocking by default -> 409. Held for the whole generation; it is never
   needed by a CV worker subprocess, so the API never waits on a subprocess while holding it.
2. ``REVIEW_MEMORY_LOCK``               - pre-existing in-process ``RLock`` (kept for in-process semantics).
3. ``identity_writer_lock(match)``      - cross-process exclusive writer for match-level identity state:
   review-history append + idempotency check, ``decisions.json`` read-modify-write, identity-memory
   refresh/rebuild/publication (blob, manifest, active pointer, rebuild marker) and reconciliation
   publication (run bundle + latest pointer). Reentrant within the owning thread.

``identity_write_section`` acquires 2 then 3. Reads take no lock: they validate manifests, checksums, pointers
and the rebuild marker, so a partially published projection is reported as NEEDS_REBUILD/STALE, never READY.
Locking prevents competing cooperating writers; it does NOT make multi-file publication transactional (D5).
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from typing import Iterator, Optional

from src.storage.local_store import LocalStorageService, StorageNotFoundError
from src.storage.process_lock import StorageLockTimeoutError, interprocess_lock

REVIEW_MEMORY_LOCK = RLock()

WRITER_LOCK_NAME = "identity_writer"
GENERATION_LOCK_NAME = "identity_generation"
DEFAULT_WRITER_TIMEOUT_SECONDS = 60.0
WRITER_TIMEOUT_ENV = "SPORTSALGO_IDENTITY_LOCK_TIMEOUT_SECONDS"

__all__ = [
    "REVIEW_MEMORY_LOCK",
    "StorageLockTimeoutError",
    "identity_generation_lock",
    "identity_lock_path",
    "identity_write_section",
    "identity_writer_lock",
    "writer_lock_timeout",
]


def writer_lock_timeout() -> float:
    raw = os.environ.get(WRITER_TIMEOUT_ENV)
    if not raw:
        return DEFAULT_WRITER_TIMEOUT_SECONDS
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_WRITER_TIMEOUT_SECONDS
    return value if value > 0 else DEFAULT_WRITER_TIMEOUT_SECONDS


def identity_lock_path(store: LocalStorageService, match_id: str, name: str) -> Path:
    """Deterministic, confined lock path for an existing match (raises on invalid identifiers)."""
    clean = store.validate_identifier(match_id, "match_id")
    store.validate_identifier(name, "lock_name")
    if not store.safe_resolve(Path("matches") / clean / "match.json").is_file():
        raise StorageNotFoundError(f"Match '{clean}' not found.")
    return store.safe_resolve(Path("matches") / clean / "locks" / f"{name}.lock")


@contextmanager
def identity_writer_lock(store: LocalStorageService, match_id: str, *,
                         timeout: Optional[float] = None) -> Iterator[Path]:
    path = identity_lock_path(store, match_id, WRITER_LOCK_NAME)
    with interprocess_lock(path, timeout=writer_lock_timeout() if timeout is None else timeout,
                           label=f"identity writer ({match_id})") as held:
        yield held


@contextmanager
def identity_write_section(store: LocalStorageService, match_id: str, *,
                           timeout: Optional[float] = None) -> Iterator[Path]:
    """REVIEW_MEMORY_LOCK (in-process) then the match identity writer lock (cross-process)."""
    with REVIEW_MEMORY_LOCK:
        with identity_writer_lock(store, match_id, timeout=timeout) as held:
            yield held


@contextmanager
def identity_generation_lock(store: LocalStorageService, match_id: str, *,
                             timeout: float = 0.0) -> Iterator[Path]:
    path = identity_lock_path(store, match_id, GENERATION_LOCK_NAME)
    with interprocess_lock(path, timeout=timeout, label=f"identity generation ({match_id})") as held:
        yield held

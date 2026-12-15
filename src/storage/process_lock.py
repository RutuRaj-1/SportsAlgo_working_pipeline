"""Cross-process advisory file locks for the local filesystem store (Phase 3 Task 3.3, risk R2).

Ownership is an operating-system lock on an open file handle, never the existence of a file:

* Windows: ``msvcrt.locking(fd, LK_NBLCK, 1)`` on byte 0 of the lock file.
* POSIX:   ``fcntl.flock(fd, LOCK_EX | LOCK_NB)``.

Both are released by the kernel when the handle is closed or the owning process exits (including crashes and
``TerminateProcess``/``SIGKILL``), so a lock file left on disk never blocks later processing. Lock files are
never deleted or replaced: deleting a file another process still holds would let a third process lock a new
inode at the same path and break mutual exclusion on POSIX.

Within one process the lock is reentrant for the owning thread (depth-counted) and mutually exclusive between
threads: a per-path ``threading.RLock`` is taken first, then the OS lock at depth 0. Both acquisitions share
one bounded deadline; failure raises :class:`StorageLockTimeoutError` (a ``StorageConflictError``, HTTP 409).
These are advisory locks: they coordinate cooperating SportsAlgo writers only.
"""

from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, Optional

from .local_store import StorageConflictError

if os.name == "nt":  # pragma: no cover - platform branch
    import msvcrt

    def _try_lock(fd: int) -> bool:
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True

    def _unlock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

    LOCK_BACKEND = "msvcrt.locking"
else:  # pragma: no cover - platform branch
    import fcntl

    def _try_lock(fd: int) -> bool:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError):
            return False
        return True

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)

    LOCK_BACKEND = "fcntl.flock"

DEFAULT_POLL_SECONDS = 0.02


class StorageLockTimeoutError(StorageConflictError):
    """A cross-process storage lock could not be acquired within its bounded timeout."""

    def __init__(self, label: str, path: Path, timeout: float) -> None:
        super().__init__(f"Timed out after {timeout:.1f}s waiting for the {label} lock; another SportsAlgo "
                         f"process is writing. Retry the request.")
        self.label = label
        self.path = path
        self.timeout = timeout


class _PathState:
    __slots__ = ("mutex", "depth", "fd")

    def __init__(self) -> None:
        self.mutex = threading.RLock()
        self.depth = 0
        self.fd: Optional[int] = None


_REGISTRY: Dict[str, _PathState] = {}
_REGISTRY_GUARD = threading.Lock()


def _state_for(path: Path) -> _PathState:
    key = os.path.normcase(os.path.abspath(str(path)))
    with _REGISTRY_GUARD:
        state = _REGISTRY.get(key)
        if state is None:
            state = _REGISTRY[key] = _PathState()
        return state


def lock_held_by_current_thread(path: Path) -> bool:
    """True when the calling thread currently owns ``path`` (diagnostics and tests)."""
    state = _state_for(path)
    if not state.mutex.acquire(blocking=False):
        return False
    try:
        return state.depth > 0
    finally:
        state.mutex.release()


@contextmanager
def interprocess_lock(path: Path, *, timeout: float, label: str = "storage",
                      poll_seconds: float = DEFAULT_POLL_SECONDS) -> Iterator[Path]:
    """Hold an exclusive, reentrant, cross-process lock on ``path`` for the duration of the block.

    ``path`` must already be validated and confined by the caller (see ``identity_lock``). ``timeout`` bounds
    the total wait (thread mutex + OS lock); ``timeout <= 0`` means a single non-blocking attempt.
    """
    path = Path(path)
    timeout = float(timeout)
    deadline = time.monotonic() + max(timeout, 0.0)
    state = _state_for(path)
    acquired = state.mutex.acquire(blocking=False) if timeout <= 0 else state.mutex.acquire(timeout=timeout)
    if not acquired:
        raise StorageLockTimeoutError(label, path, timeout)
    try:
        if state.depth == 0:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(path), os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o644)
            try:
                while not _try_lock(fd):
                    if time.monotonic() >= deadline:
                        raise StorageLockTimeoutError(label, path, timeout)
                    time.sleep(poll_seconds)
            except BaseException:
                os.close(fd)
                raise
            state.fd = fd
        state.depth += 1
        try:
            yield path
        finally:
            state.depth -= 1
            if state.depth == 0:
                fd, state.fd = state.fd, None
                try:
                    _unlock(fd)
                finally:
                    os.close(fd)
    finally:
        state.mutex.release()


@contextmanager
def interprocess_lock_waiting(path: Path, *, label: str, max_wait: float, poll_window: float = 2.0,
                              on_wait=None) -> Iterator[Path]:
    """Wait (bounded by ``max_wait``) for a lock. The first attempt is non-blocking; if it fails,
    ``on_wait(waited_seconds, first=True)`` is called immediately (so a worker can report what it is waiting for),
    then attempts continue in short windows with ``first=False``. Raises StorageLockTimeoutError at the bound."""
    deadline = time.monotonic() + max(float(max_wait), 0.0)
    attempt_timeout = 0.0
    calls = 0
    while True:
        try:
            context = interprocess_lock(path, timeout=attempt_timeout, label=label)
            held = context.__enter__()
            break
        except StorageLockTimeoutError:
            remaining = deadline - time.monotonic()
            if on_wait is not None:
                on_wait(float(max_wait) - max(remaining, 0.0), first=calls == 0)
            calls += 1
            if remaining <= 0:
                raise StorageLockTimeoutError(label, Path(path), float(max_wait)) from None
            attempt_timeout = min(poll_window, remaining)
    try:
        yield held
    finally:
        context.__exit__(None, None, None)


GPU_WORKER_LOCK = "gpu_worker"
DEFAULT_GPU_WAIT_SECONDS = 6 * 3600.0


def gpu_worker_lock_path(store) -> Path:
    """Host-wide single-GPU worker slot shared by CV pipeline jobs and identity-generation workers."""
    return store.safe_resolve(Path("locks") / f"{GPU_WORKER_LOCK}.lock")


def gpu_wait_seconds() -> float:
    try:
        value = float(os.environ.get("SPORTSALGO_GPU_WAIT_SECONDS", DEFAULT_GPU_WAIT_SECONDS))
    except ValueError:
        return DEFAULT_GPU_WAIT_SECONDS
    return value if value > 0 else DEFAULT_GPU_WAIT_SECONDS

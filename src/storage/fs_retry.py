"""Bounded retries for Windows sharing violations on atomic replace and read (D16).

On Windows, ``os.replace`` onto a file another process has open (e.g. an API status poll reading ``job.json``
while a worker publishes it) fails with ``PermissionError`` (WinError 5/32), and a reader can hit the same error
during the replace. These are transient. Retry for a bounded time; any other error, or a persistent one, is
raised unchanged. On POSIX the first attempt succeeds (rename over an open file is allowed).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

ATTEMPTS = 40
DELAY_SECONDS = 0.025


def replace_with_retry(source: str | Path, target: str | Path) -> None:
    for attempt in range(ATTEMPTS):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if os.name != "nt" or attempt == ATTEMPTS - 1:
                raise
            time.sleep(DELAY_SECONDS)


def read_bytes_with_retry(path: str | Path) -> bytes:
    for attempt in range(ATTEMPTS):
        try:
            return Path(path).read_bytes()
        except PermissionError:
            if os.name != "nt" or attempt == ATTEMPTS - 1:
                raise
            time.sleep(DELAY_SECONDS)
    raise AssertionError("unreachable")

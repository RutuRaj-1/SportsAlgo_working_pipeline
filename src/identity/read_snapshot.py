"""Request-scoped read memo (Phase 8C).

Dashboard-style read requests ask the same question many times (the freshness of one proposal run, the job's current
reconciliation run, a verified proposal run body, a render's overlay dependencies). Inside ``read_snapshot()`` the
first answer is reused for the rest of that one request; outside it nothing is cached. Like
``PlayerIdentityMemory.verified_snapshot`` this is scoped to one operation and never a global cache, and write paths
never enter it: a write always revalidates its inputs under its own locks.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

_MEMO: ContextVar[Optional[Dict[Tuple, Any]]] = ContextVar("sportsalgo_read_memo", default=None)


@contextmanager
def read_snapshot() -> Iterator[Dict[str, int]]:
    """Enable memoised reads for the current request; nested blocks share the outer memo."""
    if _MEMO.get() is not None:
        yield {"nested": 1}
        return
    memo: Dict[Tuple, Any] = {}
    token = _MEMO.set(memo)
    try:
        yield {"entries": 0}
    finally:
        _MEMO.reset(token)


def memoized(key: Tuple, compute: Callable[[], Any]) -> Any:
    """``compute()`` once per key inside an active snapshot; always recompute outside one. Exceptions are not cached."""
    memo = _MEMO.get()
    if memo is None:
        return compute()
    if key not in memo:
        memo[key] = compute()
    return memo[key]


def active() -> bool:
    return _MEMO.get() is not None

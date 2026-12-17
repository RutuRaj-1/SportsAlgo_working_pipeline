"""Suite-wide test configuration.

Phase 3D: synchronous identity execution (``sync: true`` on the generation / reconciliation routes) is disabled
in production and honoured only with SPORTSALGO_ALLOW_SYNC_IDENTITY=1. Existing tests use the synchronous path
as the reference implementation, so the suite enables it; tests/test_phase3d_safety.py removes it explicitly to
verify the production default.
"""

import os

os.environ.setdefault("SPORTSALGO_ALLOW_SYNC_IDENTITY", "1")
# Phase 8B: tests drive workflows explicitly; the background workflow runner thread stays off under pytest.
os.environ.setdefault("SPORTSALGO_WORKFLOW_RUNNER", "0")

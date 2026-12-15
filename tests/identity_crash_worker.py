"""Child process for Phase 6 crash-recovery tests: run one real identity submission and kill the process (os._exit,
no cleanup, no finally blocks) at a chosen boundary. Usage:

    python -m tests.identity_crash_worker <boundary> <kind> <match_id> <request.json>

``kind`` is ``event`` (POST /identity/events service) or ``legacy`` (submit_identity_decision). The storage root comes
from SPORTSALGO_DATA_ROOT (always a temporary test store). Exit code 23 means the process died at the boundary.
"""

from __future__ import annotations

import json
import os
import sys

CRASH_EXIT = 23


def _die(*_args, **_kwargs):
    os._exit(CRASH_EXIT)


def main() -> None:
    boundary, kind, match_id, request_path = sys.argv[1:5]
    from src.identity import identity_transactions as tx
    from src.storage import get_local_store

    if boundary == "A_before_append":
        tx.durable_append = _die
    elif boundary == "B_during_append":
        def torn(path, data, *, terminate_existing=False):
            with open(path, "ab") as fh:  # half a record reaches the disk, then the process dies
                fh.write(data[: len(data) // 2])
                fh.flush()
                os.fsync(fh.fileno())
            os._exit(CRASH_EXIT)
        tx.durable_append = torn
    elif boundary == "C_after_append_before_decisions":
        tx._project_decisions_step = _die
    elif boundary == "D_after_decisions_before_canonical":
        tx._project_canonical_step = _die
    elif boundary == "E_after_canonical_before_memory":
        tx._project_memory_step = _die
    elif boundary == "F_after_projections_before_response":
        tx._response = _die
    else:
        raise SystemExit(f"unknown boundary {boundary}")
    if kind == "legacy":
        import src.identity.human_review as hr

        if boundary == "C_after_append_before_decisions":
            hr._save_review_record = _die  # the legacy record view is the first projection after the commit
    request = json.loads(open(request_path, encoding="utf-8").read())
    store = get_local_store()
    if kind == "event":
        tx.submit_identity_event(match_id, tx.IdentityEventSubmission.model_validate(request), store=store)
    else:
        from src.identity.human_review import submit_identity_decision

        if boundary == "F_after_projections_before_response":
            real = tx.publish_identity_projections

            def publish_then_die(*args, **kwargs):
                real(*args, **kwargs)
                os._exit(CRASH_EXIT)
            tx.publish_identity_projections = publish_then_die
        submit_identity_decision(match_id, store=store, **request)
    print(json.dumps({"crashed": False}))


if __name__ == "__main__":
    main()

"""Child process for Phase 6 concurrency tests: wait for a start file, then submit one identity event through the
production service against SPORTSALGO_DATA_ROOT (a temporary test store) and print the outcome as JSON.

    python -m tests.identity_event_worker <match_id> <request.json> <start-file>
"""

from __future__ import annotations

import json
import sys
import time


def main() -> None:
    match_id, request_path, start_file = sys.argv[1:4]
    from pathlib import Path

    from src.identity import identity_transactions as tx
    from src.storage import get_local_store

    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    deadline = time.time() + 60
    while not Path(start_file).exists() and time.time() < deadline:
        time.sleep(0.005)
    try:
        code, body = tx.submit_identity_event(match_id, tx.IdentityEventSubmission.model_validate(request),
                                              store=get_local_store())
        print(json.dumps({"status": code, "event_id": body["event_id"], "replay": body["idempotent_replay"],
                          "projection_status": body["projection_status"]}))
    except tx.IdentityTransactionError as exc:
        print(json.dumps({"status": exc.http_status, "code": exc.code}))


if __name__ == "__main__":
    main()

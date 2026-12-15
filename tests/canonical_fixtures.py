"""Controlled temporary-storage fixtures for Phase 5 canonical identity tests.

Events appended here are *fixture* identity events in a temporary store. Since Phase 6 the production writer is
``POST /identity/events`` (``identity_transactions``); tests use these helpers only for setup rows a scenario does not
exercise. They never touch ``data/sportsalgo_local``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

from src.identity.roster_manager import RosterManager
from src.identity.tracklet_layer import make_tracklet_id
from src.storage import LocalStorageService, reset_local_store_cache
from src.storage.schemas import JobStatus

FPS = 30.0
VIDEO_SHA = "f" * 64


def frames(start_s: float, end_s: float, step: int = 1) -> List[int]:
    return list(range(int(round(start_s * FPS)), int(round(end_s * FPS)) + 1, step))


class CanonicalFixture:
    def __init__(self, tmp_path: Path, monkeypatch, *, name: str = "Canonical Fixture"):
        self.store = LocalStorageService(tmp_path / "store")
        monkeypatch.setenv("SPORTSALGO_DATA_ROOT", str(self.store.root))
        reset_local_store_cache()
        self.match_id = self.store.create_match(
            name=name, match_date="2026-12-15", venue="Fixture", team_a="A", team_b="B",
            competition_format="League", player_identification_conditions="Standard Jerseys",
            jersey_number_visibility="Visible", roster_available=False, has_reference_images=False,
        ).match_id
        vid_dir = self.store.safe_resolve(Path("matches") / self.match_id / "input" / "video")
        vid_dir.mkdir(parents=True, exist_ok=True)
        (vid_dir / "video_metadata.json").write_text(json.dumps({
            "schema_version": "1.0.0", "match_id": self.match_id, "original_filename": "v.mp4",
            "stored_filename": "original_video.mp4", "relative_path": f"matches/{self.match_id}/input/video/original_video.mp4",
            "file_size_bytes": 1, "sha256": VIDEO_SHA, "fps": FPS, "frame_count": 9000,
            "uploaded_at": "2026-12-15T10:00:00Z", "probing_status": "ok",
        }), encoding="utf-8")
        self.audit = self.store.safe_resolve(Path("matches") / self.match_id / "reviews" / "audit_history.jsonl")
        self._counter = 0

    # -- jobs -------------------------------------------------------------------------------------------------
    def add_job(self, tracks: Dict[int, Sequence], *, source_video_sha256: Optional[str] = VIDEO_SHA,
                synthetic: Optional[Dict[int, Iterable[int]]] = None, with_flag: bool = True) -> str:
        """``tracks``: track_id -> genuine frame ids. ``synthetic``: track_id -> synthetic frame ids."""
        job_id = self.store.create_job(
            self.match_id, pipeline_id="deep_eiou_swin6", pipeline_name="Fixture", configuration={},
            job_type="cv_pipeline", status=JobStatus.COMPLETED, current_stage="Completed",
        ).job_id
        out = self.store.get_job_output_dir(self.match_id, job_id)
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        for tid, fids in tracks.items():
            rows.extend({"frame_id": int(f), "track_id": int(tid), "is_synthetic": False, "x1": 0.0, "y1": 0.0,
                         "x2": 10.0, "y2": 30.0} for f in fids)
        for tid, fids in (synthetic or {}).items():
            rows.extend({"frame_id": int(f), "track_id": int(tid), "is_synthetic": True, "x1": 0.0, "y1": 0.0,
                         "x2": 10.0, "y2": 30.0} for f in fids)
        frame = pd.DataFrame(rows)
        if not with_flag:
            frame = frame.drop(columns=["is_synthetic"])
        frame.to_parquet(out / "stage_9_final.parquet", index=False)
        if source_video_sha256:
            (out / "effective_config.json").write_text(json.dumps({"source_video_sha256": source_video_sha256}),
                                                       encoding="utf-8")
        return job_id

    # -- roster -----------------------------------------------------------------------------------------------
    def add_player(self, name: str, jersey: str) -> str:
        mgr = RosterManager(self.store)
        team = next(t for t in mgr.get_roster(self.match_id).teams if t.side == "team_a")
        return mgr.create_player(self.match_id, team_id=team.team_id, player_name=name, jersey_number=jersey)[
            "player"]["player_id"]

    # -- events -----------------------------------------------------------------------------------------------
    def _next_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}_{self._counter:04d}"

    @staticmethod
    def ref(job_id: str, track_id: int) -> Dict:
        return {"job_id": job_id, "tracklet_id": make_tracklet_id(track_id), "source_track_id": int(track_id)}

    def append(self, row: Dict) -> Dict:
        self.audit.parent.mkdir(parents=True, exist_ok=True)
        with open(self.audit, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        return row

    def event(self, event_type: str, job_id: str, subject: int, obj: Optional[Tuple[str, int]] = None, **extra) -> str:
        event_id = extra.pop("event_id", None) or self._next_id("fx_evt")
        row = {"schema_version": "2.0.0", "event_id": event_id, "event_type": event_type,
               "match_id": extra.pop("match_id", self.match_id), "job_id": job_id, "subject": self.ref(job_id, subject),
               "reviewer": "fixture", "timestamp": f"2026-12-15T10:{self._counter // 60:02d}:{self._counter % 60:02d}Z",
               **extra}
        if obj is not None:
            row["object_tracklet"] = self.ref(*obj)
        self.append(row)
        return event_id

    def link(self, job_id: str, a: int, b: int, **extra) -> str:
        return self.event("link_tracklets", job_id, a, (job_id, b), **extra)

    def cannot_link(self, job_id: str, a: int, b: int, **extra) -> str:
        return self.event("cannot_link_tracklets", job_id, a, (job_id, b), **extra)

    def revoke(self, job_id: str, subject: int, target: str) -> str:
        return self.event("revoke", job_id, subject, revokes_event_id=target)

    def legacy(self, job_id: str, track_id: int, action: str, player_id: Optional[str] = None, **extra) -> str:
        review_id = self._next_id("fx_rev")
        state = {"confirm": "CONFIRMED", "manual_assign": "MANUALLY_ASSIGNED", "reassign": "MANUALLY_ASSIGNED",
                 "reject": "REJECTED", "mark_unknown": "UNKNOWN", "defer": "DEFERRED"}[action]
        self.append({"schema_version": "1.0.0", "review_id": review_id, "match_id": self.match_id, "job_id": job_id,
                     "tracklet_id": make_tracklet_id(track_id), "track_id": int(track_id), "action": action,
                     "lifecycle_state": state,
                     "assigned_player_id": player_id if action in ("confirm", "manual_assign", "reassign") else None,
                     "rejected_player_id": player_id if action == "reject" else None,
                     "reviewer": "fixture", "notes": None, "timestamp": f"2026-12-15T11:00:{self._counter % 60:02d}Z",
                     "evidence_snapshot": {}, "rejected_candidate_ids": [], "rejected_player_ids": [],
                     "temporal_conflict_warning": bool(extra.get("acknowledged", False))})
        return review_id

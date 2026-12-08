#!/usr/bin/env python3
"""
SportsAlgo Non-Destructive SQLite -> Local Filesystem Store Migration Utility.

Reads a legacy sportsalgo_app.db SQLite database in strictly read-only mode
(`mode=ro`), inventories database records and media directories (including
orphaned files and missing paths), detects collisions before writing, verifies
copied file sizes and SHA-256 checksums, ensures idempotency on re-runs, and
writes a timestamped report under `<SPORTSALGO_DATA_ROOT>/migration_reports/`.

Original SQLite files and legacy directories are NEVER modified or deleted.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.storage import LocalStorageService, StorageError, resolve_storage_root
from src.storage.schemas import JobStatus


class MigrationCollisionError(RuntimeError):
    """Raised when destination state conflicts and cannot be safely resolved."""


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _utc_compact() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def inspect_sqlite_source(db_path: Path, legacy_work_root: Path) -> Dict[str, Any]:
    """Read-only inspection of SQLite tables and surrounding legacy work folders."""
    if not db_path.is_file():
        return {
            "source_db_exists": False,
            "source_db_path": str(db_path),
            "counts": {"matches": 0, "reference_images": 0, "pipeline_jobs": 0, "human_reviews": 0},
            "rows": {"matches": [], "reference_images": [], "pipeline_jobs": [], "human_reviews": []},
            "orphaned_directories": [],
            "missing_files": [],
            "duplicate_ids": [],
        }

    uri = f"file:{db_path.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        existing_tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        rows: Dict[str, List[Dict[str, Any]]] = {}
        counts: Dict[str, int] = {}
        for tbl in ("matches", "reference_images", "pipeline_jobs", "human_reviews"):
            if tbl in existing_tables:
                fetched = [dict(r) for r in conn.execute(f'SELECT * FROM "{tbl}"').fetchall()]
                rows[tbl] = fetched
                counts[tbl] = len(fetched)
            else:
                rows[tbl] = []
                counts[tbl] = 0
    finally:
        conn.close()

    known_match_ids = {m["match_id"] for m in rows["matches"] if m.get("match_id")}
    missing_files: List[Dict[str, str]] = []
    orphaned_dirs: List[Dict[str, Any]] = []

    for m in rows["matches"]:
        vp = m.get("video_path")
        if vp:
            p = Path(vp)
            if not p.is_file():
                missing_files.append(
                    {"type": "match_video", "match_id": m["match_id"], "path": str(p)}
                )

    seen_ref_ids = set()
    duplicate_ids: List[Dict[str, str]] = []
    for ref in rows["reference_images"]:
        rid = ref.get("image_id")
        if rid in seen_ref_ids:
            duplicate_ids.append({"table": "reference_images", "id": str(rid)})
        seen_ref_ids.add(rid)
        fp = ref.get("file_path")
        if not fp or not Path(fp).is_file():
            missing_files.append(
                {"type": "reference_image", "image_id": str(rid), "match_id": str(ref.get("match_id")), "path": str(fp)}
            )

    for folder_name in ("matches", "reference_images"):
        base = legacy_work_root / folder_name
        if not base.is_dir():
            continue
        for sub in sorted(base.iterdir()):
            if sub.is_dir() and sub.name not in known_match_ids:
                files = [
                    {"name": f.name, "size_bytes": f.stat().st_size}
                    for f in sub.rglob("*")
                    if f.is_file()
                ]
                orphaned_dirs.append(
                    {
                        "legacy_subdir": f"{folder_name}/{sub.name}",
                        "match_id": sub.name,
                        "file_count": len(files),
                        "files": files,
                    }
                )

    return {
        "source_db_exists": True,
        "source_db_path": db_path.name,
        "source_db_size_bytes": db_path.stat().st_size,
        "counts": counts,
        "rows": rows,
        "orphaned_directories": orphaned_dirs,
        "missing_files": missing_files,
        "duplicate_ids": duplicate_ids,
    }


def run_migration(
    *,
    db_path: Path,
    legacy_work_root: Path,
    store_root: Optional[Path] = None,
    dry_run: bool = True,
    write_report: bool = True,
) -> Dict[str, Any]:
    """
    Execute either a dry-run migration audit or non-destructive migration copy.
    Stops immediately if destination collisions or checksum mismatches occur.
    """
    resolved_store_root = resolve_storage_root(store_root)
    inventory = inspect_sqlite_source(db_path, legacy_work_root)

    report: Dict[str, Any] = {
        "timestamp": _utc_now(),
        "mode": "dry_run" if dry_run else "migrate",
        "source_db_exists": inventory["source_db_exists"],
        "source_db_name": db_path.name,
        "source_counts": inventory["counts"],
        "orphaned_directories": inventory["orphaned_directories"],
        "missing_files": inventory["missing_files"],
        "duplicate_ids": inventory["duplicate_ids"],
        "plan": [],
        "migrated": {"matches": 0, "videos": 0, "references": 0, "jobs": 0, "reviews": 0},
        "skipped_existing": {"matches": 0, "videos": 0, "references": 0, "jobs": 0, "reviews": 0},
        "conflicts": [],
        "warnings": [],
        "source_preserved": True,
    }

    if inventory["orphaned_directories"]:
        report["warnings"].append(
            f"Detected {len(inventory['orphaned_directories'])} orphaned directories in legacy work root "
            "with no matching SQLite record (left untouched)."
        )
    if inventory["missing_files"]:
        report["warnings"].append(
            f"Detected {len(inventory['missing_files'])} missing referenced media files."
        )
    if inventory["duplicate_ids"]:
        report["conflicts"].append(
            {"type": "duplicate_source_ids", "details": inventory["duplicate_ids"]}
        )

    store: Optional[LocalStorageService] = None
    if not dry_run:
        store = LocalStorageService(resolved_store_root)
    elif resolved_store_root.exists():
        # Read-only check when store already exists during dry-run
        store = LocalStorageService(resolved_store_root)

    rows = inventory["rows"]
    refs_by_match: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows["reference_images"]:
        refs_by_match.setdefault(r["match_id"], []).append(r)

    jobs_by_match: Dict[str, List[Dict[str, Any]]] = {}
    for j in rows["pipeline_jobs"]:
        jobs_by_match.setdefault(j["match_id"], []).append(j)

    reviews_by_match: Dict[str, List[Dict[str, Any]]] = {}
    for rv in rows["human_reviews"]:
        reviews_by_match.setdefault(rv["match_id"], []).append(rv)

    for m in rows["matches"]:
        m_id = m["match_id"]
        plan_entry = {
            "match_id": m_id,
            "target_manifest": f"matches/{m_id}/match.json",
            "has_video": bool(m.get("video_uploaded") and m.get("video_path")),
            "reference_count": len(refs_by_match.get(m_id, [])),
            "job_count": len(jobs_by_match.get(m_id, [])),
            "review_count": len(reviews_by_match.get(m_id, [])),
        }
        report["plan"].append(plan_entry)

        if dry_run:
            # Check collision safely during dry-run if destination store exists
            if store is not None:
                dest_manifest = store.matches_dir / m_id / "match.json"
                if dest_manifest.is_file():
                    existing = store.get_match(m_id)
                    if existing.name != m["name"] or existing.created_at != m["created_at"]:
                        report["conflicts"].append(
                            {
                                "type": "match_collision",
                                "match_id": m_id,
                                "reason": "Destination match.json exists with different name/created_at.",
                            }
                        )
                    else:
                        report["skipped_existing"]["matches"] += 1
            continue

        assert store is not None
        if report["conflicts"]:
            raise MigrationCollisionError(
                f"Aborting migration due to pre-existing conflicts: {report['conflicts']}"
            )

        # 1. Match manifest (idempotent when identical, abort on collision)
        dest_manifest = store.matches_dir / m_id / "match.json"
        if dest_manifest.is_file():
            existing = store.get_match(m_id)
            if existing.name != m["name"] or existing.created_at != m["created_at"]:
                conflict = {
                    "type": "match_collision",
                    "match_id": m_id,
                    "reason": "Existing destination match.json differs from SQLite row.",
                }
                report["conflicts"].append(conflict)
                raise MigrationCollisionError(json.dumps(conflict))
            report["skipped_existing"]["matches"] += 1
        else:
            store.create_match(
                match_id=m_id,
                name=m["name"],
                match_date=m.get("match_date"),
                venue=m.get("venue"),
                team_a=m["team_a"],
                team_b=m["team_b"],
                competition_format=m["competition_format"],
                player_identification_conditions=m["player_identification_conditions"],
                jersey_number_visibility=m.get("jersey_number_visibility"),
                roster_available=bool(m.get("roster_available")),
                has_reference_images=bool(m.get("has_reference_images")),
                status=m.get("status") or "created",
                created_at=m.get("created_at"),
            )
            report["migrated"]["matches"] += 1

        # 2. Match video (verify size and SHA-256; never overwrite conflicting file)
        vp_str = m.get("video_path")
        if m.get("video_uploaded") and vp_str:
            src_video = Path(vp_str)
            existing_vmeta = store.get_video_metadata(m_id)
            if not src_video.is_file():
                report["warnings"].append(
                    f"Match {m_id}: source video missing at {src_video}; metadata preserved without file copy."
                )
            elif existing_vmeta is not None:
                src_sha = _sha256(src_video)
                if existing_vmeta.sha256 != src_sha:
                    conflict = {
                        "type": "video_checksum_collision",
                        "match_id": m_id,
                        "source_sha256": src_sha,
                        "dest_sha256": existing_vmeta.sha256,
                    }
                    report["conflicts"].append(conflict)
                    raise MigrationCollisionError(json.dumps(conflict))
                report["skipped_existing"]["videos"] += 1
            else:
                vmeta = store.copy_existing_video_for_migration(
                    m_id,
                    source_path=src_video,
                    original_filename=m.get("video_filename") or src_video.name,
                )
                if vmeta.file_size_bytes != src_video.stat().st_size:
                    raise MigrationCollisionError(f"Video size mismatch for match {m_id}")
                report["migrated"]["videos"] += 1

        # 3. Reference images
        for ref in refs_by_match.get(m_id, []):
            r_id = ref["image_id"]
            src_ref = Path(ref["file_path"])
            if not src_ref.is_file():
                report["warnings"].append(
                    f"Reference {r_id} ({m_id}): source image missing at {src_ref}; skipped."
                )
                continue
            src_bytes = src_ref.read_bytes()
            src_sha = hashlib.sha256(src_bytes).hexdigest()
            existing_assets = store._read_ref_manifest_unlocked(m_id).assets
            matched_asset = next((a for a in existing_assets if a.asset_id == r_id), None)
            if matched_asset is not None:
                if matched_asset.sha256 != src_sha:
                    conflict = {
                        "type": "reference_checksum_collision",
                        "asset_id": r_id,
                        "match_id": m_id,
                    }
                    report["conflicts"].append(conflict)
                    raise MigrationCollisionError(json.dumps(conflict))
                report["skipped_existing"]["references"] += 1
            else:
                saved = store.save_reference_image(
                    m_id,
                    asset_id=r_id,
                    content=src_bytes,
                    original_filename=ref.get("file_name") or src_ref.name,
                    category=ref["category"],
                    team=ref.get("team"),
                    player_name=ref.get("player_name"),
                    jersey_number=ref.get("jersey_number"),
                    description=ref.get("description"),
                    tags=ref.get("tags"),
                    mime_type=ref.get("mime_type"),
                    uploaded_at=ref.get("created_at"),
                )
                if saved.sha256 != src_sha or saved.file_size_bytes != len(src_bytes):
                    raise MigrationCollisionError(f"Reference checksum verification failed for {r_id}")
                report["migrated"]["references"] += 1

        # 4. Pipeline jobs
        for j in jobs_by_match.get(m_id, []):
            j_id = j["job_id"]
            job_json_path = store.matches_dir / m_id / "jobs" / j_id / "job.json"
            try:
                cfg = json.loads(j.get("configuration") or "{}")
            except json.JSONDecodeError:
                cfg = {}
            raw_status = (j.get("status") or "queued").lower()
            try:
                st_enum = JobStatus(raw_status)
            except ValueError:
                st_enum = JobStatus.QUEUED

            if job_json_path.is_file():
                existing_job = store.get_job(j_id, match_id=m_id)
                if existing_job["pipeline_id"] != j["pipeline_id"]:
                    conflict = {"type": "job_collision", "job_id": j_id, "match_id": m_id}
                    report["conflicts"].append(conflict)
                    raise MigrationCollisionError(json.dumps(conflict))
                report["skipped_existing"]["jobs"] += 1
            else:
                store.create_job(
                    m_id,
                    job_id=j_id,
                    pipeline_id=j["pipeline_id"],
                    pipeline_name=j["pipeline_name"],
                    configuration=cfg,
                    status=st_enum,
                    progress_pct=int(j.get("progress_pct") or 0),
                    current_stage=j.get("current_stage") or "Queued for Worker Execution",
                    started_at=j.get("started_at"),
                    completed_at=j.get("completed_at"),
                    error_message=j.get("error_message"),
                )
                report["migrated"]["jobs"] += 1

        # 5. Human reviews
        for rv in reviews_by_match.get(m_id, []):
            rv_id = rv["review_id"]
            rev_path = store.matches_dir / m_id / "reviews" / f"{rv_id}.json"
            if rev_path.is_file():
                report["skipped_existing"]["reviews"] += 1
            else:
                store.save_review(
                    m_id,
                    review_id=rv_id,
                    track_id=int(rv["track_id"]),
                    action=rv["action"],
                    assigned_player_id=rv.get("assigned_player_id"),
                    assigned_player_name=rv.get("assigned_player_name"),
                    confidence=float(rv.get("confidence") or 1.0),
                    reviewer=rv.get("reviewer") or "Analyst",
                    notes=rv.get("notes"),
                    created_at=rv.get("created_at"),
                )
                report["migrated"]["reviews"] += 1

    if write_report and resolved_store_root.exists():
        reports_dir = resolved_store_root / "migration_reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        suffix = "dry_run" if dry_run else "executed"
        report_file = reports_dir / f"sqlite_migration_{suffix}_{_utc_compact()}.json"
        report_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        report["report_file"] = f"migration_reports/{report_file.name}"

    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Non-destructive SQLite to SportsAlgo local filesystem store migration."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=REPO_ROOT / "data" / "work" / "sportsalgo_app.db",
        help="Path to legacy SQLite database.",
    )
    parser.add_argument(
        "--legacy-work-root",
        type=Path,
        default=REPO_ROOT / "data" / "work",
        help="Path to legacy work root containing old matches/ and reference_images/.",
    )
    parser.add_argument(
        "--store-root",
        type=Path,
        default=None,
        help="Override target local storage root (defaults to SPORTSALGO_DATA_ROOT or data/sportsalgo_local).",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", help="Inspect and generate plan without writing match data (default).")
    group.add_argument("--execute", action="store_true", help="Perform non-destructive migration copy.")
    parser.add_argument("--no-report", action="store_true", help="Skip saving JSON report file.")
    args = parser.parse_args()

    dry = not args.execute
    try:
        res = run_migration(
            db_path=args.db,
            legacy_work_root=args.legacy_work_root,
            store_root=args.store_root,
            dry_run=dry,
            write_report=not args.no_report,
        )
        print(json.dumps(res, indent=2))
        return 1 if res.get("conflicts") else 0
    except MigrationCollisionError as exc:
        print(json.dumps({"error": "migration_collision", "detail": str(exc)}, indent=2), file=sys.stderr)
        return 2
    except StorageError as exc:
        print(json.dumps({"error": "storage_error", "detail": str(exc)}, indent=2), file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())

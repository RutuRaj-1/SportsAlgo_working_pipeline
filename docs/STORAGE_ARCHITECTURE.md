# SportsAlgo Local-First Storage & Data Flow Architecture

## 1. Overview

The modern SportsAlgo Match Intelligence application persists all operational data using a **local-first filesystem architecture** rooted at `SPORTSALGO_DATA_ROOT` (default: `data/sportsalgo_local/`).

- **No local SQLite dependency** for active `/api` workflows.
- **No PostgreSQL, Redis, RQ, or AWS S3 requirement** for local operation.
- **No background CV worker or pipeline execution** in Prompt 03; processing jobs persist queued manifests cleanly for later pipeline integration.

## 2. End-to-End Architecture & Future CV Boundary

```text
+-----------+     HTTPS/REST      +-----------------+     Python API     +----------------------+
| Operator  | <-----------------> | React Frontend  | <----------------> | FastAPI Backend      |
| (Browser) |   (/api/* + /app)   | (Vite / TS)     |   (src/api_router) | (src/server.py)      |
+-----------+                     +-----------------+                    +----------+-----------+
                                                                                    |
                                                                                    v
                                                                      +---------------------------+
                                                                      | LocalStorageService       |
                                                                      | (src/storage/local_store) |
                                                                      | Locking: threading.RLock  |
                                                                      +-------------+-------------+
                                                                                    |
                                  +-------------------------------------------------+---------------------------------+
                                  |                                                 |                                 |
                                  v                                                 v                                 v
                      +------------------------+                       +------------------------+        +------------------------+
                      | store_manifest.json    |                       | matches/<MATCH_ID>/    |        | .trash/ &              |
                      | (format & schema v1.0) |                       |  - match.json          |        | migration_reports/     |
                      +------------------------+                       |  - input/video/        |        +------------------------+
                                                                       |  - references/         |
                                                                       |  - knowledge/          |
                                                                       |  - jobs/<JOB_ID>/      |
                                                                       |  - reviews/<REV_ID>    |
                                                                       |  - outputs/<JOB_ID>/   |
                                                                       +-----------+------------+
                                                                                   |
                                           ========================================+========================================
                                           FUTURE CV EXECUTION BOUNDARY (Prompts 04–05 — NOT YET IMPLEMENTED IN PROMPT 03)
                                           =================================================================================
                                           [Future Prompt 04: Input & Reference Interpretation]
                                             Reads: input/video/*, references/manifest.json, knowledge/operator_knowledge.json
                                           [Future Prompt 05: Modular exp_det_track Execution]
                                             Reads: jobs/<JOB_ID>/job.json -> Writes: outputs/<JOB_ID>/*.parquet & events.jsonl
```

## 3. Storage Root Configuration & Startup Validation

- **Environment Variable:** `SPORTSALGO_DATA_ROOT` (configurable relative to repository root or absolute; defaults to `data/sportsalgo_local/`).
- **Working-Directory Independence:** Root resolution uses `Path(__file__).resolve().parents[2]` (`src/storage/local_store.py`) and does not depend on the caller's terminal working directory.
- **Startup Initialization:** Both `src/server.py` and `src/api_router.py` invoke `get_local_store()` on initialization, creating `matches/`, `.trash/`, and `migration_reports/`, verifying read/write permissions with a temporary canary file, and validating `store_manifest.json`.
- **Health Exposure:** `/api/health` and `/api/system/capabilities` report `storage_ready` and the non-sensitive `storage_location` label without exposing private machine paths.

## 4. Directory Layout & Folder Responsibilities

```text
data/sportsalgo_local/
├── store_manifest.json
├── matches/
│   └── <MATCH_ID>/
│       ├── match.json
│       ├── input/
│       │   ├── video/
│       │   │   ├── original_video.<ext>
│       │   │   └── video_metadata.json
│       │   └── supplementary/
│       ├── references/
│       │   ├── team_a/
│       │   ├── team_b/
│       │   ├── kits/
│       │   ├── players/
│       │   ├── other/
│       │   └── manifest.json
│       ├── knowledge/
│       │   └── operator_knowledge.json
│       ├── jobs/
│       │   └── <JOB_ID>/
│       │       ├── job.json
│       │       ├── events.jsonl
│       │       ├── logs/
│       │       │   └── job.log
│       │       └── artifacts/
│       ├── outputs/
│       │   └── <JOB_ID>/
│       └── reviews/
│           └── <REVIEW_ID>.json
├── .trash/
└── migration_reports/
```

## 5. Manifest Schemas, Stable IDs & File Safety

- **Schema Definitions:** Versioned Pydantic models (`schema_version = "1.0.0"`) in `src/storage/schemas.py`.
- **Stable Identifiers:** Matches (`match_<hex8>`), Assets (`img_<hex10>`), Jobs (`job_<hex8>`), Reviews (`rev_<hex8>`). Original user filenames are sanitized and stored purely as metadata (`original_filename`), never as primary IDs.
- **Atomic Writes:** Serialized manifests are schema-validated via Pydantic, JSON-roundtrip checked, written to a same-directory temporary file with `flush()` + `os.fsync()`, and swapped atomically with `os.replace()`.
- **Concurrency & Locking Model:** Synchronized via per-store `threading.RLock`, making concurrent request handling safe within a **single FastAPI/Uvicorn worker process** (`--workers 1`). Multi-process file locking is not implemented.
- **Path Safety:** `safe_resolve()` rejects empty paths, absolute paths, `..` traversal, and symlinks resolving outside `SPORTSALGO_DATA_ROOT`.
- **Upload Validation & Non-Overwriting:**
  - Reference images check JPEG/PNG/WebP magic signatures, MIME, extension, and `SPORTSALGO_MAX_IMAGE_MB` (default 20 MB), writing unique `{asset_id}_{stem}{ext}` files with SHA-256 digests.
  - Video uploads check container signatures (MP4/MOV/MKV/WebM/AVI) and stream in `1 MiB` chunks up to `SPORTSALGO_MAX_VIDEO_MB` (default 4096 MB) while hashing SHA-256 without loading videos into RAM. Subsequent uploads receive unique `upload_<ts>_<hex6>.<ext>` names and append history to `previous_uploads` rather than overwriting `original_video`.
- **Recoverable Archival:** Deleting a match moves `matches/<MATCH_ID>` to `.trash/<MATCH_ID>_<ts>_<hex>`; deleting a reference moves the asset file to `.trash/` and removes it from active `references/manifest.json`.
- **SQLite Migration (`scripts/migrate_sqlite_to_local_store.py`):** Opens source SQLite read-only (`mode=ro`), supports `--dry-run` and `--execute`, verifies copied SHA-256 checksums and file sizes, prevents duplicate writes on re-runs, aborts on manifest collisions, leaves source databases/directories untouched, and outputs reports under `migration_reports/`.

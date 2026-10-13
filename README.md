# Football Vision

Player and football tracking, with player enrollment and reidentification(currently using Insight Face)


## Repo Structure

```
football_vision/
├── src/
│   ├── server.py              # FastAPI app: dashboard, upload, job queue
│   ├── enroll_api.py          # Player enrollment backend
│   ├── jobs.py                # RQ job orchestration (main pipeline)
│   ├── config.py              # All env-driven configuration
│   ├── track.py               # YOLO + ByteTrack player tracking
│   ├── export.py              # JSONL → players.parquet + frames.parquet
│   ├── ball.py                # Ball detection (custom YOLO model)
│   ├── ball_track.py          # Ball trajectory smoothing/interpolation
│   ├── db_ingest.py           # Parquet → Postgres (chunked inserts)
│   ├── face_embedder.py       # InsightFace/ArcFace wrapper
│   ├── export_player_faces_db.py
│   ├── extract_track_face_embeddings_fast.py
│   ├── match_tracks_to_players.py  # Cosine-sim face matching
│   ├── merge_players_identity.py
│   ├── render_identity_demo.py     # Renders named boxes on video
│   ├── render_ball_track.py
│   ├── render_player_track.py
│   └── worker.py              # Container worker entrypoint
├── sql/
│   ├── schema.sql             # Core DB schema
│   └── face_schema.sql        # Face embedding tables
├── web/
│   └── enroll.html            # Enrollment frontend
├── docker/
│   ├── Dockerfile.api
│   └── Dockerfile.worker
├── docker-compose.yaml
├── requirements.prod.txt
├── models/                    # YOLO weights (gitignored)
└── data/                      # Videos, outputs (gitignored)
```

## Setup

You need: Python 3.11 (local) or 3.10 (containers), AWS CLI, SSH access to VPS + Runpod, and Docker on VPS.

### Local

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.prod.txt
```

### VPS

Everything on VPS runs in Docker. SSH in and bring it up:

```bash
ssh <user>@<vps-host>
cd /opt/football_vision
docker compose up -d
docker compose ps   # should show: api, redis, timescaledb, adminer, metabase
```

| Service | Port | What it does |
|---------|------|--------------|
| API | `:8000` | FastAPI dashboard, job queue |
| Redis | `:6379` | Job queue backend |
| TimescaleDB | `:5432` | Postgres + time-series |
| Adminer | `:8080` | DB browser |
| Metabase | `:3000` | Analytics dashboards |

### Runpod (GPU worker)

VPS queues the jobs, Runpod does the GPU work (tracking, ball detection, face embeddings).

```bash
cd /workspace/football_vision
source .venv/bin/activate
set -a && source .env.runpod && set +a
export PYTHONPATH="$(pwd)"
rq worker football --url "$REDIS_URL"
```

If the pod was just redeployed and the venv is missing:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.prod.txt
pip install insightface onnxruntime-gpu
```

Make sure `models/yolov8m.pt` and `models/ball_best.pt` exist, otherwise download them from S3 or shared storage.

## Runpod Paths

```
/workspace/football_vision/        # repo root (APP_ROOT)
├── .env.runpod                    # all credentials live here
├── models/
│   ├── yolov8m.pt                 # player detection
│   └── ball_best.pt              # ball detection
└── src/

/tmp/football_work/                # working directory (WORK_ROOT)
├── matches/<match_id>/input.mp4   # downloaded from S3
├── outputs/<match_id>/            # parquets, jsonl outputs
└── logs/<match_id>/pipeline.log
```

## Environment Variables

Everything is configured through env vars (see `src/config.py`). On the VPS they come from `.env` via docker-compose, on Runpod from `.env.runpod`.

Main difference: VPS uses Docker hostnames (`redis`, `timescaledb`) while Runpod needs the actual VPS IP.

**`.env.runpod` contents:**

| Variable | Meaning | Example / Notes |
|----------|---------|-----------------|
| `REDIS_URL` | Redis connection used by API and Runpod RQ worker | `redis://<vps-host>:6379/0` |
| `RQ_QUEUE` | Queue name | `football` |
| `DB_DSN` / `DB_URL` | Postgres/Timescale SQLAlchemy URL | `postgresql+psycopg2://<user>:<password>@<host>:5432/football_vision` |
| `S3_BUCKET` | Bucket name | `<your-bucket-name>` |
| `S3_PREFIX` | Prefix under bucket | `football-vision-2026` |
| `AWS_REGION` | S3 region | `ap-south-1` |
| `AWS_ACCESS_KEY_ID` | S3 credential | Do not commit. Use env file. |
| `AWS_SECRET_ACCESS_KEY`| S3 credential | Do not commit. Use env file. |
| `WORK_ROOT` | Local working dir for videos and outputs | `/tmp/football_work` on Runpod; `/app/work` in containers |
| `LOG_ROOT` | Pipeline logs path | `/tmp/football_work/logs` |
| `APP_ROOT` | Repo root inside worker | `/workspace/football_vision` on Runpod or `/app` in container |
| `MATCH_ID` | Current match id | `match_004` |
| `VIDEO_PATH` | Local source video path | `/tmp/football_work/matches/match_004/input.mp4` |
| `BALL_MODEL_PATH` | Ball detector model path | `models/ball_best.pt` |
| `FPS` | Video FPS override | `25.0` |
| `TARGET_FPS` | DB ingest downsample target | `10.0` |

## Pipeline

`jobs.py` orchestrates everything. When a job is picked up, it runs these steps:

| # | Script | Output | What it does |
|---|--------|--------|--------------|
| 1 | — | `input.mp4` | Download video from S3 |
| 2 | `track.py` | `player_tracks.jsonl` | YOLO detection + ByteTrack tracking |
| 3 | `export.py` | `players.parquet`, `frames.parquet` | Convert tracks to structured data |
| 4 | `ball.py` | `ball_detections.jsonl` | Ball detection (custom YOLO) |
| 5 | `ball_track.py` | `ball_track.parquet` | Smooth + interpolate ball trajectory |
| 6 | Face pipeline* | `identity_<match>.parquet` | Face crop → embed → match to enrolled players |
| 7 | `db_ingest.py` | Postgres rows | Write parquets into DB tables |
| 8 | — | S3 upload | Push outputs + logs back to S3 |

*Face pipeline runs 4 scripts in sequence: `export_player_faces_db.py` → `extract_track_face_embeddings_fast.py` → `match_tracks_to_players.py` → `merge_players_identity.py`. Only runs if face matching is enabled for the job.

### Running a match

1. **Upload video** — must be named `input.mp4`, the pipeline hardcodes this:
   ```bash
   aws s3 cp video.mp4 s3://<bucket>/<prefix>/videos/<match_id>/input.mp4
   ```

2. **Start worker** on Runpod (see Runpod setup above)

3. **Queue the job** — either from the dashboard at `http://<vps-host>:8000/dashboard`, or via CLI on VPS

4. **Watch it run:**
   ```bash
   tail -f /tmp/football_work/logs/<match_id>/pipeline.log
   # each step prints EXIT CODE: 0 when it finishes successfully
   ```

## Database

Schema lives in `sql/schema.sql` and `sql/face_schema.sql`. Main tables:

- `matches` — one row per match
- `players` — enrolled player info
- `player_faces` — 512-d face embeddings
- `player_positions` — tracking data (downsampled to ~10 FPS)
- `ball_positions` — ball trajectory
- `track_identity` — auto face matching results
- `track_identity_manual` — manual overrides
- `track_identity_final` — view that combines both (manual given more priority)

## S3 Layout

```
<bucket>/<prefix>/
├── videos/<match_id>/input.mp4
├── outputs/<match_id>/*.parquet
├── logs/<match_id>/pipeline.log
└── enroll/player_NNNNNN/*.jpg
```

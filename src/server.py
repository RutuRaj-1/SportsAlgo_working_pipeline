from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

try:
    import boto3
except ImportError:
    boto3 = None

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

try:
    from redis import Redis
    from rq import Queue
except ImportError:
    Redis = None
    Queue = None

REPO_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = Path(os.getenv("WORK_ROOT", str(REPO_ROOT / "data" / "work")))

PUBLIC_HOST = (
    os.getenv("PUBLIC_HOST")
    or os.getenv("PUBLIC_BASE_URL", "").replace("http://", "").replace("https://", "")
    or "<IP>"
)

REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
redis_conn = Redis.from_url(REDIS_URL) if Redis else None

QUEUE_NAME = os.getenv("RQ_QUEUE", "football")
queue = Queue(QUEUE_NAME, connection=redis_conn, default_timeout=60 * 60 * 8) if (Queue and redis_conn) else None

S3_BUCKET = os.getenv("S3_BUCKET", "").strip()
S3_PREFIX = os.getenv("S3_PREFIX", "").strip("/")

AWS_REGION = os.getenv("AWS_REGION")
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")

ENABLE_ENROLL = os.getenv("ENABLE_ENROLL", "1") == "1"

# Initialize authoritative local filesystem storage root for modern workflow
LOCAL_STORAGE_HEALTH = {"storage_ready": False}
try:
    from src.storage import get_local_store

    _local_store = get_local_store()
    LOCAL_STORAGE_HEALTH = _local_store.get_health_info()
    print(f"[OK] SportsAlgo Local Store ready at {_local_store.get_public_root_label()}")
except Exception as e:
    LOCAL_STORAGE_HEALTH = {"storage_ready": False, "error": str(e)}
    print("[WARN] Failed to initialize SportsAlgo Local Store:", e)

app = FastAPI(title="Football Vision MVP")

# Enable CORS for modern React frontend
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount modern SportsAlgo Match Analysis API Router
try:
    from src.api_router import router as modern_api_router
    app.include_router(modern_api_router)
    print("[OK] SportsAlgo Modern API router mounted at /api")
except Exception as e:
    print("[WARN] Failed to load modern API router:", e)


@app.on_event("startup")
def _on_startup_recover_jobs():
    try:
        from src.pipeline import get_pipeline_runner
        from src.storage import get_local_store

        st = get_local_store()
        resumed = get_pipeline_runner().recover_queued_jobs(st)
        if resumed:
            print(f"[OK] Resumed {len(resumed)} queued CV job(s) on startup.")
    except Exception as exc:
        print("[WARN] Startup queued CV job recovery failed:", exc)
    try:
        from src.identity import generation_jobs
        from src.storage import get_local_store

        outcomes = generation_jobs.recover_jobs(
            get_local_store(), enqueue=generation_jobs.get_identity_generation_runner().enqueue)
        if outcomes:
            print(f"[OK] Identity generation job recovery: {[o['outcome'] for o in outcomes]}")
    except Exception as exc:
        print("[WARN] Startup identity generation job recovery failed:", exc)
    try:
        from src.identity.canonical_store import recover_identity_projections
        from src.storage import get_local_store

        # D5 projection recovery: decisions.json is rebuilt only where it diverges from the authoritative audit, and a
        # canonical projection only where one was already published and is now stale/corrupt (no mass migration).
        if os.environ.get("SPORTSALGO_IDENTITY_STARTUP_REPAIR", "1") != "0":
            outcomes = recover_identity_projections(get_local_store(), repair=True)
            repaired = [o["match_id"] for o in outcomes
                        if (o.get("decisions") or {}).get("status") == "REPAIRED" or "canonical" in o]
            if repaired:
                print(f"[OK] Identity projection recovery repaired: {repaired}")
    except Exception as exc:
        print("[WARN] Startup identity projection recovery failed:", exc)


@app.on_event("startup")
def _on_startup_workflows():
    """Phase 8B: resume RUNNING automated workflows (children are recovered by their own job recovery above)."""
    if os.environ.get("SPORTSALGO_WORKFLOW_RUNNER", "1") == "0":
        return
    try:
        from src.identity.workflows import get_workflow_runner

        get_workflow_runner().start()
    except Exception as exc:
        print("[WARN] Workflow runner failed to start:", exc)


@app.on_event("shutdown")
def _on_shutdown_pipeline_runner():
    try:
        from src.identity.workflows import get_workflow_runner

        get_workflow_runner().stop()
    except Exception:
        pass
    try:
        from src.pipeline import get_pipeline_runner

        get_pipeline_runner().shutdown(wait=False)
    except Exception:
        pass
    try:
        from src.identity.generation_jobs import get_identity_generation_runner

        get_identity_generation_runner().shutdown(wait=False)  # stops dispatch; workers keep running and own their jobs
    except Exception:
        pass

# Mount compiled modern React frontend if available
FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if FRONTEND_DIST.exists():
    try:
        from fastapi.staticfiles import StaticFiles
        app.mount("/app", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend_app")
        print("[OK] Modern React frontend mounted at /app")
    except Exception as e:
        print("[WARN] Failed to mount frontend app:", e)

ENROLL_AVAILABLE = False
ENROLL_ERROR: Optional[str] = None

if ENABLE_ENROLL:
    try:
        from src.enroll_api import app as enroll_app
        app.mount("/enroll", enroll_app)
        ENROLL_AVAILABLE = True
        print("[OK] Enrollment enabled at /enroll")
    except Exception as e:
        ENROLL_ERROR = repr(e)
        ENROLL_AVAILABLE = False
        print("[WARN] Enrollment failed to load:", ENROLL_ERROR)


def s3_client():
    if not S3_BUCKET:
        return None
    return boto3.client(
        "s3",
        region_name=AWS_REGION,
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
    )


def build_s3_key(*parts: str) -> str:
    clean_parts = [p.strip("/") for p in parts if p and p.strip("/")]
    if S3_PREFIX:
        return "/".join([S3_PREFIX] + clean_parts)
    return "/".join(clean_parts)


def upload_file_to_s3(local_path: str, key: str) -> str:
    client = s3_client()
    if client is None:
        raise RuntimeError("S3_BUCKET is not configured")
    client.upload_file(local_path, S3_BUCKET, key)
    return f"s3://{S3_BUCKET}/{key}"


@app.get("/", response_class=HTMLResponse)
def home():
    return RedirectResponse("/dashboard")


@app.get("/health")
def health():
    return {
        "ok": True,
        "queue": QUEUE_NAME,
        "redis_url": REDIS_URL,
        "s3_bucket": S3_BUCKET,
        "s3_prefix": S3_PREFIX,
        "enroll_enabled": ENABLE_ENROLL,
        "enroll_available": ENROLL_AVAILABLE,
        "enroll_error": ENROLL_ERROR,
    }


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    enroll_html = (
        f'<p>Open this on phone: <b>http://{PUBLIC_HOST}:8000/enroll/</b></p>'
        f'<a href="/enroll/">Open Enrollment</a>'
        if ENROLL_AVAILABLE
        else "<p><b>Enrollment:</b> disabled on this server build.</p>"
    )

    enroll_hint = (
        f"<pre style='background:#f6f6f6;padding:10px;white-space:pre-wrap'>{ENROLL_ERROR}</pre>"
        if ENROLL_ERROR
        else ""
    )

    return HTMLResponse(f"""
    <html>
    <body style="font-family:Arial;max-width:920px;margin:auto;padding:16px;">
      <h2>Football Vision MVP</h2>

      <h3>0) Health</h3>
      <ul>
        <li>Queue: <b>{QUEUE_NAME}</b></li>
        <li>Redis: <b>{REDIS_URL}</b></li>
        <li>S3 Bucket: <b>{S3_BUCKET or 'NOT SET'}</b></li>
        <li>S3 Prefix: <b>{S3_PREFIX or '(none)'}</b></li>
      </ul>

      <h3>1) Player Enrollment (Phone)</h3>
      {enroll_html}
      {enroll_hint}

      <h3>2) Upload Match Video</h3>
      <form action="/upload_video" method="post" enctype="multipart/form-data">
        <input name="match_id" placeholder="match_001" required style="width:100%;padding:10px;margin:6px 0;" />
        <input type="file" name="video" required style="width:100%;padding:10px;margin:6px 0;" />
        <button type="submit" style="width:100%;padding:12px;">Upload to VPS + S3</button>
      </form>

      <h3>3) Start Processing</h3>
      <form action="/run" method="post">
        <input name="match_id" placeholder="match_001" required style="width:100%;padding:10px;margin:6px 0;" />
        <label><input type="checkbox" name="include_face" value="1" checked /> Include face pipeline</label><br/><br/>
        <button type="submit" style="width:100%;padding:12px;">Enqueue Match Job</button>
      </form>

      <h3>4) Check Job Status</h3>
      <form action="/status" method="get">
        <input name="job_id" placeholder="paste job_id" style="width:100%;padding:10px;margin:6px 0;" />
        <button type="submit" style="width:100%;padding:12px;">Check</button>
      </form>

      <h3>5) Dashboards</h3>
      <ul>
        <li>Adminer: http://{PUBLIC_HOST}:8080</li>
        <li>Metabase: http://{PUBLIC_HOST}:3000</li>
      </ul>
    </body>
    </html>
    """)


@app.post("/upload_video")
async def upload_video(match_id: str = Form(...), video: UploadFile = File(...)):
    match_dir = WORK_ROOT / "matches" / match_id
    match_dir.mkdir(parents=True, exist_ok=True)

    local_path = match_dir / "input.mp4"
    local_path.write_bytes(await video.read())

    s3_key = build_s3_key("videos", match_id, "input.mp4")
    s3_uri = upload_file_to_s3(str(local_path), s3_key) if S3_BUCKET else None

    return JSONResponse(
        {
            "ok": True,
            "match_id": match_id,
            "local_path": str(local_path),
            "s3_key": s3_key,
            "s3_uri": s3_uri,
        }
    )


@app.post("/run")
def run(match_id: str = Form(...), include_face: Optional[str] = Form("1")):
    from src.jobs import run_pipeline_job

    do_face = include_face == "1"
    job = queue.enqueue(
        run_pipeline_job,
        match_id,
        do_face,
        job_timeout=60 * 60 * 8,
        result_ttl=60 * 60 * 24,
    )
    return JSONResponse(
        {
            "ok": True,
            "job_id": job.id,
            "match_id": match_id,
            "queue": QUEUE_NAME,
            "include_face": do_face,
        }
    )


@app.get("/status")
def status(job_id: str):
    from rq.job import Job

    job = Job.fetch(job_id, connection=redis_conn)
    return JSONResponse(
        {
            "id": job.id,
            "status": job.get_status(),
            "enqueued_at": str(job.enqueued_at),
            "started_at": str(job.started_at),
            "ended_at": str(job.ended_at),
            "result": job.result,
            "error_tail": job.exc_info[-2000:] if job.exc_info else None,
        }
    )

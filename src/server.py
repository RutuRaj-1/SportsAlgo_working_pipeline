from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import boto3
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from redis import Redis
from rq import Queue

WORK_ROOT = Path(os.getenv("WORK_ROOT", "/app/work"))
WORK_ROOT.mkdir(parents=True, exist_ok=True)

PUBLIC_HOST = (
    os.getenv("PUBLIC_HOST")
    or os.getenv("PUBLIC_BASE_URL", "").replace("http://", "").replace("https://", "")
    or "<IP>"
)

REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
redis_conn = Redis.from_url(REDIS_URL)

QUEUE_NAME = os.getenv("RQ_QUEUE", "football")
queue = Queue(QUEUE_NAME, connection=redis_conn, default_timeout=60 * 60 * 8)

S3_BUCKET = os.getenv("S3_BUCKET", "").strip()
S3_PREFIX = os.getenv("S3_PREFIX", "").strip("/")

AWS_REGION = os.getenv("AWS_REGION")
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")

ENABLE_ENROLL = os.getenv("ENABLE_ENROLL", "1") == "1"

app = FastAPI(title="Football Vision MVP")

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
# from __future__ import annotations

# import os
# from pathlib import Path

# from fastapi import FastAPI, UploadFile, File, Form
# from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
# from redis import Redis
# from rq import Queue

# WORK_ROOT = Path(os.getenv("WORK_ROOT", "/app/work"))
# WORK_ROOT.mkdir(parents=True, exist_ok=True)

# PUBLIC_HOST = os.getenv("PUBLIC_HOST") or os.getenv("PUBLIC_BASE_URL", "").replace("http://", "").replace("https://", "") or "<IP>"

# REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
# redis_conn = Redis.from_url(REDIS_URL)

# # IMPORTANT: must match your worker queue name
# QUEUE_NAME = os.getenv("RQ_QUEUE", "football")
# queue = Queue(QUEUE_NAME, connection=redis_conn, default_timeout=60 * 60 * 8)

# app = FastAPI(title="Football Vision MVP")

# # ----------------------------
# # Optional Enrollment
# # ----------------------------
# ENABLE_ENROLL = os.getenv("ENABLE_ENROLL", "0") == "1"
# ENROLL_AVAILABLE = False
# ENROLL_ERROR = None

# if ENABLE_ENROLL:
#     try:
#         from src.enroll_api import app as enroll_app  # may fail if insightface missing
#         app.mount("/enroll", enroll_app)
#         ENROLL_AVAILABLE = True
#         print("[OK] Enrollment enabled at /enroll")
#     except Exception as e:
#         ENROLL_ERROR = repr(e)
#         ENROLL_AVAILABLE = False
#         print("[WARN] Enrollment failed to load, continuing without it:", ENROLL_ERROR)


# @app.get("/", response_class=HTMLResponse)
# def home():
#     return RedirectResponse("/dashboard")


# @app.get("/health")
# def health():
#     return {"ok": True, "queue": QUEUE_NAME, "enroll_enabled": ENABLE_ENROLL, "enroll_available": ENROLL_AVAILABLE}


# @app.get("/dashboard", response_class=HTMLResponse)
# def dashboard():
#     enroll_line = (
#         f'<p>Open this on phone: <b>http://{PUBLIC_HOST}:8000/enroll/</b></p><a href="/enroll/">Open Enrollment</a>'
#         if ENROLL_AVAILABLE
#         else f"<p><b>Enrollment:</b> disabled on this server build.</p>"
#     )
#     enroll_hint = f"<pre style='background:#f6f6f6;padding:10px;white-space:pre-wrap'>{ENROLL_ERROR}</pre>" if ENROLL_ERROR else ""

#     return HTMLResponse(f"""
#     <html><body style="font-family:Arial;max-width:820px;margin:auto;padding:16px;">
#       <h2>Football Vision MVP</h2>

#       <h3>0) Health</h3>
#       <p>Queue: <b>{QUEUE_NAME}</b></p>
#       <p>Redis: <b>{REDIS_URL}</b></p>

#       <h3>1) Player Enrollment (Phone)</h3>
#       {enroll_line}
#       {enroll_hint}

#       <h3>2) Upload Match Video</h3>
#       <form action="/upload_video" method="post" enctype="multipart/form-data">
#         <input name="match_id" placeholder="match_001" required style="width:100%;padding:10px;margin:6px 0;" />
#         <input type="file" name="video" required style="width:100%;padding:10px;margin:6px 0;" />
#         <button type="submit" style="width:100%;padding:12px;">Upload</button>
#       </form>

#       <h3>3) Start Processing</h3>
#       <form action="/run" method="post">
#         <input name="match_id" placeholder="match_001" required style="width:100%;padding:10px;margin:6px 0;" />
#         <button type="submit" style="width:100%;padding:12px;">Enqueue Job</button>
#       </form>

#       <h3>4) Check Status</h3>
#       <form action="/status" method="get">
#         <input name="job_id" placeholder="paste job_id" style="width:100%;padding:10px;margin:6px 0;" />
#         <button type="submit" style="width:100%;padding:12px;">Check</button>
#       </form>

#       <h3>DB / Dashboards</h3>
#       <ul>
#         <li>Adminer: http://{PUBLIC_HOST}:8080</li>
#         <li>Metabase: http://{PUBLIC_HOST}:3000</li>
#       </ul>
#     </body></html>
#     """)


# @app.post("/upload_video")
# async def upload_video(match_id: str = Form(...), video: UploadFile = File(...)):
#     match_dir = WORK_ROOT / "matches" / match_id
#     match_dir.mkdir(parents=True, exist_ok=True)
#     out_path = match_dir / "input.mp4"
#     out_path.write_bytes(await video.read())
#     return JSONResponse({"ok": True, "match_id": match_id, "path": str(out_path)})


# @app.post("/run")
# def run(match_id: str = Form(...)):
#     from src.jobs import run_pipeline_job
#     job = queue.enqueue(run_pipeline_job, match_id)
#     return JSONResponse({"ok": True, "job_id": job.id, "match_id": match_id, "queue": QUEUE_NAME})


# @app.get("/status")
# def status(job_id: str):
#     from rq.job import Job
#     job = Job.fetch(job_id, connection=redis_conn)
#     return JSONResponse({
#         "id": job.id,
#         "status": job.get_status(),
#         "enqueued_at": str(job.enqueued_at),
#         "started_at": str(job.started_at),
#         "ended_at": str(job.ended_at),
#         "result": job.result,
#         "error_tail": job.exc_info[-1500:] if job.exc_info else None
#     })
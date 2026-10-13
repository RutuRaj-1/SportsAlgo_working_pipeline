from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from typing import List

import boto3
import psycopg2
import psycopg2.extras
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from redis import Redis
from rq import Queue

DB_DSN_PG = os.getenv(
    "DB_DSN_PG",
    "postgres://piccolo:piccolo_pass@timescaledb:5432/football_vision"
)

ENROLL_DIR = Path(os.getenv("ENROLL_DIR", "/app/work/enroll_images"))
ENROLL_DIR.mkdir(parents=True, exist_ok=True)

WEB_DIR = Path("web")
WEB_DIR.mkdir(exist_ok=True)

REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
QUEUE_NAME = os.getenv("RQ_QUEUE", "football")
redis_conn = Redis.from_url(REDIS_URL)
queue = Queue(QUEUE_NAME, connection=redis_conn, default_timeout=60 * 60 * 8)

S3_BUCKET = os.getenv("S3_BUCKET", "").strip()
S3_PREFIX = os.getenv("S3_PREFIX", "").strip("/")
AWS_REGION = os.getenv("AWS_REGION")
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")

AUTO_ENQUEUE_ENROLL_EMBED = os.getenv("AUTO_ENQUEUE_ENROLL_EMBED", "1") == "1"

app = FastAPI(title="Football Vision Enrollment API")
app.mount("/web", StaticFiles(directory=str(WEB_DIR)), name="web")


def db_conn():
    return psycopg2.connect(DB_DSN_PG)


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


def upload_file_to_s3(local_path: str, key: str):
    client = s3_client()
    if client is None:
        return None
    client.upload_file(local_path, S3_BUCKET, key)
    return f"s3://{S3_BUCKET}/{key}"


def get_or_create_player(name: str, phone: str, team: str) -> int:
    name = (name or "").strip()
    phone = (phone or "").strip()
    team = (team or "").strip() or None

    if not phone:
        raise ValueError("phone is required")

    with db_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("SELECT player_id, name FROM players WHERE phone = %s", (phone,))
            row = cur.fetchone()
            if row:
                player_id = int(row["player_id"])
                cur.execute(
                    """
                    UPDATE players
                    SET name = COALESCE(NULLIF(%s,''), name),
                        team = COALESCE(%s, team)
                    WHERE player_id = %s
                    """,
                    (name, team, player_id),
                )
                return player_id

            cur.execute("SELECT COALESCE(MAX(player_id), 0) AS mx FROM players")
            mx = int(cur.fetchone()["mx"])
            player_id = mx + 1

            cur.execute(
                "INSERT INTO players (player_id, name, phone, team) VALUES (%s, %s, %s, %s)",
                (player_id, name, phone, team),
            )
            return player_id


def insert_player_image(player_id: int, image_path: str, s3_uri: str | None):
    with db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO player_images (player_id, image_path, s3_uri)
                VALUES (%s, %s, %s)
                """,
                (player_id, image_path, s3_uri),
            )


@app.get("/", response_class=HTMLResponse)
def root():
    html_path = WEB_DIR / "enroll.html"
    if not html_path.exists():
        return HTMLResponse("<h3>Missing web/enroll.html</h3>")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.post("/api/enroll")
async def enroll_player(
    name: str = Form(...),
    phone: str = Form(...),
    team: str = Form(""),
    images: List[UploadFile] = File(...),
):
    name = name.strip()
    phone = phone.strip()
    team = team.strip()

    if not phone:
        raise HTTPException(status_code=400, detail="phone is required")
    if not images:
        raise HTTPException(status_code=400, detail="at least one image is required")

    try:
        player_id = get_or_create_player(name=name, phone=phone, team=team)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"player upsert failed: {e}")

    player_dir = ENROLL_DIR / f"player_{player_id:06d}"
    player_dir.mkdir(parents=True, exist_ok=True)

    saved_images = []
    uploaded_images = []

    for idx, image in enumerate(images[:12], start=1):
        ext = Path(image.filename or "").suffix.lower() or ".jpg"
        filename = f"{int(time.time() * 1000)}_{idx:02d}_{uuid.uuid4().hex[:6]}{ext}"
        out_path = player_dir / filename

        data = await image.read()
        out_path.write_bytes(data)

        s3_key = build_s3_key("enroll", f"player_{player_id:06d}", filename)
        s3_uri = upload_file_to_s3(str(out_path), s3_key)

        insert_player_image(player_id, str(out_path), s3_uri)

        saved_images.append(str(out_path))
        if s3_uri:
            uploaded_images.append(s3_uri)

    embed_job_id = None
    if AUTO_ENQUEUE_ENROLL_EMBED:
        from src.jobs import run_enrollment_embeddings_job
        job = queue.enqueue(
            run_enrollment_embeddings_job,
            player_id,
            job_timeout=60 * 60 * 2,
            result_ttl=60 * 60 * 24,
        )
        embed_job_id = job.id

    return JSONResponse(
        {
            "ok": True,
            "player_id": player_id,
            "name": name,
            "phone": phone,
            "team": team,
            "saved_images": saved_images,
            "uploaded_images": uploaded_images,
            "embed_job_id": embed_job_id,
        }
    )
# from __future__ import annotations

# import os
# import time
# from pathlib import Path
# from typing import List, Optional

# import cv2
# import numpy as np
# import psycopg2
# import psycopg2.extras
# from fastapi import FastAPI, File, Form, UploadFile, HTTPException
# from fastapi.responses import HTMLResponse, JSONResponse
# from fastapi.staticfiles import StaticFiles

# from src.core.face_embedder import InsightFaceEmbedder

# # ----------------------------
# # Config
# # ----------------------------
# DB_DSN = os.getenv("DB_DSN", "postgres://piccolo:piccolo_pass@timescaledb:5432/football_vision")
# ENROLL_DIR = Path(os.getenv("ENROLL_DIR", "data/processed/enroll_images"))
# ENROLL_DIR.mkdir(parents=True, exist_ok=True)

# # embedding quality gates (tune later)
# embedder = InsightFaceEmbedder(
#     ctx_id=-1,               # CPU
#     det_size=(640, 640),
#     min_det_score=0.55,
#     min_face_size=60,
#     min_blur_score=40.0,
# )

# app = FastAPI(title="Football Vision Enrollment API")

# # Serve static web page
# WEB_DIR = Path("web")
# WEB_DIR.mkdir(exist_ok=True)
# app.mount("/web", StaticFiles(directory=str(WEB_DIR)), name="web")


# def db_conn():
#     return psycopg2.connect(DB_DSN)


# def get_or_create_player(name: str, phone: str) -> int:
#     """
#     Upsert by phone. Returns player_id.
#     If phone exists, updates name if missing.
#     If not exists, creates a new player_id (max+1).
#     """
#     with db_conn() as conn:
#         with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
#             # try find by phone
#             cur.execute("SELECT player_id, name FROM players WHERE phone = %s", (phone,))
#             row = cur.fetchone()
#             if row:
#                 player_id = int(row["player_id"])
#                 # update name if empty and new provided
#                 if (row["name"] is None or str(row["name"]).strip() == "") and name.strip():
#                     cur.execute("UPDATE players SET name=%s WHERE player_id=%s", (name, player_id))
#                 return player_id

#             # allocate new player_id (simple for MVP)
#             cur.execute("SELECT COALESCE(MAX(player_id), 0) AS mx FROM players")
#             mx = int(cur.fetchone()["mx"])
#             player_id = mx + 1

#             cur.execute(
#                 "INSERT INTO players (player_id, name, phone) VALUES (%s, %s, %s)",
#                 (player_id, name, phone),
#             )
#             return player_id


# def insert_face_embedding(
#     player_id: int,
#     embedding: np.ndarray,
#     det_score: float,
#     blur_score: float,
#     source: str,
#     image_path: str
# ):
#     emb_list = [float(x) for x in embedding.reshape(-1).tolist()]  # to float8[]
#     with db_conn() as conn:
#         with conn.cursor() as cur:
#             cur.execute(
#                 """
#                 INSERT INTO player_faces (player_id, embedding, det_score, blur_score, source, image_path)
#                 VALUES (%s, %s, %s, %s, %s, %s)
#                 """,
#                 (player_id, emb_list, float(det_score), float(blur_score), source, image_path),
#             )


# @app.get("/", response_class=HTMLResponse)
# def root():
#     # serve the enrollment page
#     html = (WEB_DIR / "enroll.html").read_text(encoding="utf-8") if (WEB_DIR / "enroll.html").exists() else "<h3>Missing web/enroll.html</h3>"
#     return HTMLResponse(html)


# @app.post("/api/enroll")
# async def enroll_player(
#     name: str = Form(...),
#     phone: str = Form(...),
#     images: List[UploadFile] = File(...),
# ):
#     """
#     Receives multiple captured images, embeds server-side, stores multiple embeddings per player.
#     """
#     name = name.strip()
#     phone = phone.strip()

#     if not phone:
#         raise HTTPException(status_code=400, detail="phone is required")

#     if len(images) == 0:
#         raise HTTPException(status_code=400, detail="at least one image is required")

#     # Upsert player first (one player per batch)
#     player_id = get_or_create_player(name=name, phone=phone)

#     saved_images: List[str] = []
#     inserted = 0
#     rejected: List[dict] = []

#     for idx, image in enumerate(images, start=1):
#         # Save upload to disk (optional but recommended for audit)
#         ts = int(time.time() * 1000)
#         safe_phone = "".join([c for c in phone if c.isdigit() or c in "+-_"])
#         out_path = ENROLL_DIR / f"{safe_phone}_{ts}_{idx}.jpg"

#         data = await image.read()
#         out_path.write_bytes(data)
#         saved_images.append(str(out_path))

#         # Read image via OpenCV
#         bgr = cv2.imread(str(out_path))
#         if bgr is None:
#             rejected.append({"file": image.filename, "reason": "could_not_decode", "saved_image": str(out_path)})
#             continue

#         res = embedder.extract_best_face(bgr)
#         if res is None:
#             rejected.append({"file": image.filename, "reason": "no_good_face_detected", "saved_image": str(out_path)})
#             continue

#         # Insert embedding row
#         insert_face_embedding(
#             player_id=player_id,
#             embedding=res.embedding,
#             det_score=res.det_score,
#             blur_score=res.blur_score,
#             source="enroll_web",
#             image_path=str(out_path),
#         )
#         inserted += 1

#     if inserted == 0:
#         return JSONResponse(
#             status_code=422,
#             content={
#                 "ok": False,
#                 "reason": "no_good_faces_in_any_image",
#                 "hint": "Retake: good light, face centered, closer, minimal blur.",
#                 "saved_images": saved_images,
#                 "rejected": rejected,
#             },
#         )

#     return {
#         "ok": True,
#         "player_id": player_id,
#         "name": name,
#         "phone": phone,
#         "inserted": inserted,
#         "total_uploaded": len(images),
#         "saved_images": saved_images,
#         "rejected": rejected,
#         "message": "Enrollment saved. Aim for 4–6 good photos per player (front/left/right/near/far).",
#     }

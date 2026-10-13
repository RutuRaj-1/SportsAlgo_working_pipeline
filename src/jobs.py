from __future__ import annotations

import os
import subprocess
from pathlib import Path
from datetime import datetime
from urllib.parse import urlparse

import boto3
import numpy as np
from PIL import Image
from sqlalchemy import create_engine, text

DB_DSN = os.getenv("DB_DSN")
if not DB_DSN:
    raise RuntimeError("Missing DB_DSN env var")

engine = create_engine(DB_DSN, pool_pre_ping=True)

WORK_ROOT = Path(os.getenv("WORK_ROOT", "/app/work"))
LOG_ROOT = Path(os.getenv("LOG_ROOT", "/app/work/logs"))
APP_ROOT = os.getenv("APP_ROOT", "/app")

S3_BUCKET = os.getenv("S3_BUCKET", "").strip()
S3_PREFIX = os.getenv("S3_PREFIX", "").strip("/")
AWS_REGION = os.getenv("AWS_REGION")
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")

FPS = os.getenv("FPS", "25.0")
TARGET_FPS = os.getenv("TARGET_FPS", "10.0")

WORK_ROOT.mkdir(parents=True, exist_ok=True)
LOG_ROOT.mkdir(parents=True, exist_ok=True)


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


def upload_dir_to_s3(local_dir: str, prefix: str):
    c = s3_client()
    if c is None:
        return []
    local_dir = Path(local_dir)
    uploaded = []
    for p in local_dir.rglob("*"):
        if p.is_file():
            key = f"{prefix}/{p.relative_to(local_dir)}"
            c.upload_file(str(p), S3_BUCKET, key)
            uploaded.append(f"s3://{S3_BUCKET}/{key}")
    return uploaded


def run_cmd(cmd, log_path: Path, env: dict):
    app_root = env.get("APP_ROOT") or os.getenv("APP_ROOT") or "/app"

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write("\n\n" + "=" * 80 + "\n")
        f.write(f"[{datetime.utcnow().isoformat()}] RUN: {' '.join(cmd)}\n")
        f.write(f"[{datetime.utcnow().isoformat()}] CWD: {app_root}\n")
        f.flush()

        proc = subprocess.Popen(
            cmd,
            stdout=f,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=app_root,
        )
        rc = proc.wait()
        f.write(f"[{datetime.utcnow().isoformat()}] EXIT CODE: {rc}\n")
        f.flush()
        if rc != 0:
            raise RuntimeError(f"Command failed: {' '.join(cmd)} (rc={rc})")


def _download_s3_uri_to_local(s3_uri: str, local_path: Path):
    p = urlparse(s3_uri)
    bucket = p.netloc
    key = p.path.lstrip("/")
    local_path.parent.mkdir(parents=True, exist_ok=True)
    s3 = s3_client()
    if s3 is None:
        raise RuntimeError("S3 client unavailable while trying to download enrollment image")
    s3.download_file(bucket, key, str(local_path))


def run_enrollment_embeddings_job(player_id: int):
    from src.core.face_embedder import InsightFaceEmbedder

    local_dir = WORK_ROOT / "enroll_embed" / f"player_{player_id:06d}"
    local_dir.mkdir(parents=True, exist_ok=True)

    with engine.begin() as conn:
        rows = conn.execute(
            text("SELECT id, image_path, s3_uri FROM player_images WHERE player_id = :p ORDER BY id"),
            {"p": player_id},
        ).mappings().all()

    if not rows:
        return {"ok": False, "player_id": player_id, "reason": "no player_images rows"}

    embedder = InsightFaceEmbedder(
        ctx_id=int(os.getenv("FACE_CTX_ID", "0")),
        det_size=(640, 640),
        min_det_score=0.55,
        min_face_size=60,
        min_blur_score=40.0,
    )

    inserted = 0
    skipped = 0

    for r in rows:
        image_path = r["image_path"]
        s3_uri = r["s3_uri"]

        local_path = Path(image_path) if image_path else None

        if not local_path or not local_path.exists():
            if s3_uri and s3_uri.startswith("s3://"):
                local_path = local_dir / Path(urlparse(s3_uri).path).name
                _download_s3_uri_to_local(s3_uri, local_path)
            else:
                skipped += 1
                continue

        try:
            pil = Image.open(local_path).convert("RGB")
            rgb = np.array(pil)
            bgr = rgb[:, :, ::-1].copy()

            res = embedder.extract_best_face(bgr)
            if res is None:
                skipped += 1
                continue

            emb_list = [float(x) for x in res.embedding.reshape(-1).tolist()]

            with engine.begin() as conn:
                conn.execute(
                    text(
                    ),
                    {
                        "player_id": player_id,
                        "embedding": emb_list,
                        "det_score": float(res.det_score),
                        "blur_score": float(res.blur_score),
                        "source": "runpod_enroll_embed",
                        "image_path": str(local_path),
                    },
                )
            inserted += 1

        except Exception as e:
            print(f"[WARN] enrollment embedding failed for player_id={player_id}, image={local_path}: {e}")
            skipped += 1

    return {"ok": True, "player_id": player_id, "inserted": inserted, "skipped": skipped}


def run_prepare_enrollment_embeddings_job():
    with engine.begin() as conn:
        players_missing = conn.execute(
            text(
            )
        ).scalars().all()

    if not players_missing:
        print("[INFO] All enrolled players already have embeddings")
        return {"ok": True, "players_missing": 0, "details": []}

    print(f"[INFO] Preparing missing enrollment embeddings for {len(players_missing)} players")
    details = []
    for pid in players_missing:
        res = run_enrollment_embeddings_job(int(pid))
        details.append(res)
        print(f"[INFO] enrollment embed result for player_id={pid}: {res}")

    return {"ok": True, "players_missing": len(players_missing), "details": details}


def run_pipeline_job(match_id: str, do_face: bool = False):
    match_dir = WORK_ROOT / "matches" / match_id
    video_path = match_dir / "input.mp4"
    video_path.parent.mkdir(parents=True, exist_ok=True)

    if not video_path.exists():
        print("[INFO] Local video missing. Downloading from S3...")
        s3 = s3_client()
        if s3 is None:
            raise RuntimeError("S3 client unavailable and local video missing")
        key = build_s3_key("videos", match_id, "input.mp4")
        s3.download_file(S3_BUCKET, key, str(video_path))
        print("[OK] Downloaded video from S3")

    log_dir = LOG_ROOT / match_id
    log_file = log_dir / "pipeline.log"

    with engine.begin() as conn:
        conn.execute(
            text(
            ),
            {"match_id": match_id, "video_path": str(video_path), "fps": float(FPS)},
        )

    env = os.environ.copy()
    env["MATCH_ID"] = match_id
    env["VIDEO_PATH"] = str(video_path)
    env["FPS"] = str(FPS)
    env["TARGET_FPS"] = str(TARGET_FPS)
    env["APP_ROOT"] = APP_ROOT

    out_processed = WORK_ROOT / "outputs" / match_id
    out_processed.mkdir(parents=True, exist_ok=True)

    env["TRACKS_OUTPUT_PATH"] = str(out_processed / "player_tracks.jsonl")
    env["TRACKS_JSONL_PATH"] = str(out_processed / "player_tracks.jsonl")
    env["PLAYERS_PARQUET_PATH"] = str(out_processed / "players.parquet")
    env["FRAMES_PARQUET_PATH"] = str(out_processed / "frames.parquet")

    env["BALL_JSONL_PATH"] = str(out_processed / "ball_detections.jsonl")
    env["BALL_DETECTIONS_JSONL"] = str(out_processed / "ball_detections.jsonl")
    env["BALL_TRACK_PARQUET_PATH"] = str(out_processed / "ball_track.parquet")

    env["PLAYERS_PARQUET"] = str(out_processed / "players.parquet")
    env["BALL_PARQUET"] = str(out_processed / "ball_track.parquet")
    env["DB_URL"] = DB_DSN

    # face outputs
    env["PLAYERS_DB_PATH"] = str(WORK_ROOT / "players_db.parquet")
    env["IDENTITY_OUTPUT_PATH"] = str(out_processed / f"identity_{match_id}.parquet")
    env["TRACK_FACE_EMBEDDINGS_PATH"] = str(out_processed / f"track_face_embeddings_{match_id}.parquet")
    env["MERGED_IDENTITY_OUTPUT_PATH"] = str(out_processed / f"merged_identity_{match_id}.parquet")

    steps = [
        ["python", "src/track.py"],
        ["python", "src/export.py"],
        ["python", "src/ball.py"],
        ["python", "src/ball_track.py"],
    ]

    if do_face:
        # Ensure enrolled players have embeddings BEFORE face matching
        prep = run_prepare_enrollment_embeddings_job()
        print(f"[INFO] Enrollment embedding preparation result: {prep}")

        steps += [
            ["python", "src/export_player_faces_db.py"],
            ["python", "-m", "src.extract_track_face_embeddings_fast"],
            ["python", "src/match_tracks_to_players.py"],
            ["python", "src/merge_players_identity.py"],
        ]

    steps += [["python", "src/db_ingest.py"]]

    for cmd in steps:
        run_cmd(cmd, log_file, env)

    out_prefix = build_s3_key("outputs", match_id)
    log_prefix = build_s3_key("logs", match_id)

    uploaded = upload_dir_to_s3(str(out_processed), out_prefix)
    uploaded_logs = upload_dir_to_s3(str(log_dir), log_prefix)

    return {
        "match_id": match_id,
        "processed_dir": str(out_processed),
        "log_file": str(log_file),
        "s3_outputs": uploaded,
        "s3_logs": uploaded_logs,
        "done": True,
        "face_enabled": do_face,
    }

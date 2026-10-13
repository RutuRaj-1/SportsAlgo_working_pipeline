# src/prepare_enrollment_embeddings.py
import os
import tempfile
from urllib.parse import urlparse

import boto3
import psycopg2
import numpy as np

from src.core.face_embedder import InsightFaceEmbedder


def _s3_client():
    return boto3.client(
        "s3",
        region_name=os.getenv("AWS_REGION"),
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    )


def _download_s3(s3_uri: str, dest: str):
    p = urlparse(s3_uri)
    bucket = p.netloc
    key = p.path.lstrip("/")
    s3 = _s3_client()
    s3.download_file(bucket, key, dest)


def run_prepare_enrollment_embeddings():
    """
    Generate embeddings for players who have images but no embeddings yet.
    """

    db = psycopg2.connect(os.getenv("DB_DSN"))
    cur = db.cursor()

    cur.execute(
        """
        SELECT DISTINCT pi.player_id
        FROM player_images pi
        LEFT JOIN player_faces pf ON pf.player_id = pi.player_id
        WHERE pf.player_id IS NULL
        """
    )
    players = [r[0] for r in cur.fetchall()]

    if not players:
        print("[INFO] All players already have embeddings")
        return

    print(f"[INFO] Preparing embeddings for {len(players)} players")

    embedder = InsightFaceEmbedder()

    for pid in players:

        cur.execute(
            """
            SELECT image_path, s3_uri
            FROM player_images
            WHERE player_id=%s
            """,
            (pid,),
        )

        rows = cur.fetchall()

        for image_path, s3_uri in rows:

            local_path = image_path

            if not os.path.exists(local_path) and s3_uri:
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
                _download_s3(s3_uri, tmp.name)
                local_path = tmp.name

            try:
                emb, det_score, blur = embedder.embed_image(local_path)
            except Exception as e:
                print("[WARN] embedding failed:", e)
                continue

            cur.execute(
                """
                INSERT INTO player_faces
                (player_id, embedding, det_score, blur_score, source, image_path)
                VALUES (%s,%s,%s,%s,%s,%s)
                """,
                (
                    pid,
                    emb.tolist(),
                    float(det_score),
                    float(blur),
                    "enroll",
                    image_path,
                ),
            )

        db.commit()

    cur.close()
    db.close()

    print("[OK] Enrollment embeddings prepared")
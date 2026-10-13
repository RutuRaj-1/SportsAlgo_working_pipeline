# src/db_ingest.py
from __future__ import annotations

import os
import math
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

# -------------------------
# ENV / CONFIG
# -------------------------

DB_URL = os.getenv(
    "DB_URL",
    "postgresql+psycopg2://piccolo:piccolo_pass@localhost:5432/football_vision"
)

MATCH_ID = os.getenv("MATCH_ID", "match_001")
VIDEO_PATH = os.getenv("VIDEO_PATH", "data/raw/input.mp4")

FPS = float(os.getenv("FPS", "25.0"))

TARGET_FPS = float(os.getenv("TARGET_FPS", "10.0"))
DOWNSAMPLE_EVERY_N_FRAMES = max(1, int(round(FPS / TARGET_FPS)))

PLAYERS_PARQUET = os.getenv(
    "PLAYERS_PARQUET",
    os.getenv("PLAYERS_PARQUET_PATH", "data/processed/players.parquet")
)
BALL_PARQUET = os.getenv(
    "BALL_PARQUET",
    os.getenv("BALL_TRACK_PARQUET_PATH", "data/processed/ball_track_day9.parquet")
)

IDENTITY_PARQUET = os.getenv("IDENTITY_OUTPUT_PATH", f"data/processed/identity_{MATCH_ID}.parquet")
ALT_IDENTITY_PARQUET = os.getenv("ALT_IDENTITY_PARQUET", f"data/processed/identity_{MATCH_ID}.parquet")
ALT2_IDENTITY_PARQUET = os.getenv("ALT2_IDENTITY_PARQUET", "data/processed/identity_match_001.parquet")

PLAYERS_DB_PARQUET = os.getenv(
    "PLAYERS_DB_PATH",
    os.getenv("PLAYERS_DB_PARQUET", "data/processed/players_db.parquet")
)

# Chunk sizes: tune if needed
BALL_INSERT_CHUNKSIZE = int(os.getenv("BALL_INSERT_CHUNKSIZE", "5000"))
PLAYER_INSERT_CHUNKSIZE = int(os.getenv("PLAYER_INSERT_CHUNKSIZE", "5000"))

engine = create_engine(DB_URL, pool_pre_ping=True)


def _pick_identity_path() -> str:
    for p in [IDENTITY_PARQUET, ALT_IDENTITY_PARQUET, ALT2_IDENTITY_PARQUET]:
        if p and os.path.exists(p):
            return p
    return ""


def _chunked_to_sql(df: pd.DataFrame, table_name: str, chunksize: int):
    """
    Writes a dataframe in chunks to avoid gigantic single INSERT statements.
    """
    if df.empty:
        print(f"[WARN] {table_name}: dataframe empty, skipping insert.")
        return

    total = len(df)
    n_chunks = math.ceil(total / chunksize)

    for i in range(n_chunks):
        start = i * chunksize
        end = min((i + 1) * chunksize, total)
        batch = df.iloc[start:end].copy()

        with engine.begin() as conn:
            batch.to_sql(
                table_name,
                conn,
                if_exists="append",
                index=False,
                method="multi",
                chunksize=chunksize,
            )

        print(f"[OK] {table_name}: inserted rows {start:,} → {end - 1:,} / {total:,}")


def upsert_match():
    with engine.begin() as conn:
        conn.execute(
            text("""
                INSERT INTO matches (match_id, video_path, fps)
                VALUES (:match_id, :video_path, :fps)
                ON CONFLICT (match_id) DO UPDATE SET
                  video_path = EXCLUDED.video_path,
                  fps = EXCLUDED.fps
            """),
            {"match_id": MATCH_ID, "video_path": VIDEO_PATH, "fps": FPS},
        )


def cleanup_existing_match_rows():
    """
    Make reruns for the same match_id overwrite previous analytics instead of duplicating.
    Only affects this match_id.
    """
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM track_identity WHERE match_id = :match_id"), {"match_id": MATCH_ID})
        conn.execute(text("DELETE FROM player_positions WHERE match_id = :match_id"), {"match_id": MATCH_ID})
        conn.execute(text("DELETE FROM ball_positions WHERE match_id = :match_id"), {"match_id": MATCH_ID})
    print(f"[OK] Cleared old analytics rows for match_id={MATCH_ID}")


def upsert_players_from_players_db():
    if not os.path.exists(PLAYERS_DB_PARQUET):
        print("[WARN] players_db.parquet not found; skipping players upsert.")
        return

    db = pd.read_parquet(PLAYERS_DB_PARQUET)
    if "player_id" not in db.columns:
        print("[WARN] players_db.parquet missing player_id; skipping.")
        return

    if "name" not in db.columns:
        db["name"] = None
    if "jersey" not in db.columns:
        db["jersey"] = None
    if "team" not in db.columns:
        db["team"] = None
    if "phone" not in db.columns:
        db["phone"] = None

    rows = db[["player_id", "name", "jersey", "team", "phone"]].drop_duplicates("player_id")

    with engine.begin() as conn:
        for r in rows.itertuples(index=False):
            conn.execute(
                text("""
                    INSERT INTO players (player_id, name, jersey, team, phone)
                    VALUES (:player_id, :name, :jersey, :team, :phone)
                    ON CONFLICT (player_id) DO UPDATE SET
                      name = COALESCE(EXCLUDED.name, players.name),
                      jersey = COALESCE(EXCLUDED.jersey, players.jersey),
                      team = COALESCE(EXCLUDED.team, players.team),
                      phone = COALESCE(EXCLUDED.phone, players.phone)
                """),
                {
                    "player_id": int(r.player_id),
                    "name": None if pd.isna(r.name) else str(r.name),
                    "jersey": None if pd.isna(r.jersey) else str(r.jersey),
                    "team": None if pd.isna(r.team) else str(r.team),
                    "phone": None if pd.isna(r.phone) else str(r.phone),
                },
            )


def upsert_track_identity():
    id_path = _pick_identity_path()
    if not id_path:
        print("[WARN] No identity parquet found; skipping track_identity upsert.")
        return

    ident = pd.read_parquet(id_path)

    if ident.empty:
        print("[WARN] Identity parquet is empty; skipping track_identity upsert.")
        return

    if "match_id" not in ident.columns:
        ident["match_id"] = MATCH_ID
    if "id_method" not in ident.columns:
        ident["id_method"] = "face"
    if "score" not in ident.columns:
        ident["score"] = None

    ident = ident.dropna(subset=["player_id"])
    if ident.empty:
        print("[WARN] Identity parquet has no assigned player_id rows; skipping track_identity upsert.")
        return

    ident = ident[["match_id", "track_id", "player_id", "id_method", "score"]]

    with engine.begin() as conn:
        for r in ident.itertuples(index=False):
            conn.execute(
                text("""
                    INSERT INTO track_identity (match_id, track_id, player_id, id_method, score)
                    VALUES (:match_id, :track_id, :player_id, :id_method, :score)
                    ON CONFLICT (match_id, track_id) DO UPDATE SET
                      player_id = EXCLUDED.player_id,
                      id_method = EXCLUDED.id_method,
                      score = EXCLUDED.score
                """),
                {
                    "match_id": str(r.match_id),
                    "track_id": int(r.track_id),
                    "player_id": int(r.player_id),
                    "id_method": None if pd.isna(r.id_method) else str(r.id_method),
                    "score": None if pd.isna(r.score) else float(r.score),
                },
            )

    print(f"[OK] Upserted track_identity from: {id_path}")


def ingest_ball_positions():
    if not os.path.exists(BALL_PARQUET):
        raise FileNotFoundError(BALL_PARQUET)

    ball = pd.read_parquet(BALL_PARQUET).copy()

    if ball.empty:
        print("[WARN] ball parquet is empty; skipping ball_positions insert.")
        return

    if "timestamp_s" not in ball.columns:
        raise ValueError("ball parquet must contain timestamp_s")

    if "cx" in ball.columns:
        ball = ball.rename(columns={"cx": "x"})
    if "cy" in ball.columns:
        ball = ball.rename(columns={"cy": "y"})

    ball["t_ms"] = (ball["timestamp_s"] * 1000).round().astype("int64")
    ball["match_id"] = MATCH_ID

    if "conf" not in ball.columns:
        ball["conf"] = None
    if "status" not in ball.columns:
        ball["status"] = None

    out = ball[["match_id", "t_ms", "frame_id", "x", "y", "conf", "status"]].copy()
    _chunked_to_sql(out, "ball_positions", BALL_INSERT_CHUNKSIZE)
    print(f"[OK] Inserted ball_positions rows: {len(out):,}")


def ingest_player_positions_downsampled():
    if not os.path.exists(PLAYERS_PARQUET):
        raise FileNotFoundError(PLAYERS_PARQUET)

    players = pd.read_parquet(PLAYERS_PARQUET).copy()

    if players.empty:
        print("[WARN] players parquet is empty; skipping player_positions insert.")
        return

    required = {"frame_id", "timestamp_s", "track_id", "x1", "y1", "x2", "y2"}
    missing = required - set(players.columns)
    if missing:
        raise ValueError(f"players.parquet missing columns: {missing}")

    id_path = _pick_identity_path()
    if id_path:
        ident = pd.read_parquet(id_path)
        if not ident.empty and "track_id" in ident.columns and "player_id" in ident.columns:
            ident_small = ident[["track_id", "player_id"]].drop_duplicates("track_id")
            players = players.merge(ident_small, on="track_id", how="left")
        else:
            players["player_id"] = np.nan
    else:
        players["player_id"] = np.nan

    players["x"] = (players["x1"] + players["x2"]) / 2.0
    players["y"] = (players["y1"] + players["y2"]) / 2.0
    players["w"] = (players["x2"] - players["x1"])
    players["h"] = (players["y2"] - players["y1"])

    players["t_ms"] = (players["timestamp_s"] * 1000).round().astype("int64")
    players["match_id"] = MATCH_ID

    players = players[players["frame_id"] % DOWNSAMPLE_EVERY_N_FRAMES == 0].copy()

    if "conf" not in players.columns:
        players["conf"] = None

    out = players[
        ["match_id", "t_ms", "frame_id", "player_id", "track_id", "x", "y", "w", "h", "conf"]
    ].copy()

    _chunked_to_sql(out, "player_positions", PLAYER_INSERT_CHUNKSIZE)
    print(f"[OK] Inserted player_positions rows (downsampled): {len(out):,}")
    print(f"[INFO] Downsample every N frames = {DOWNSAMPLE_EVERY_N_FRAMES} (target {TARGET_FPS} fps)")


def main():
    print("[INFO] DB_URL:", DB_URL)
    print("[INFO] MATCH_ID:", MATCH_ID)
    print("[INFO] VIDEO_PATH:", VIDEO_PATH)
    print("[INFO] FPS:", FPS, "TARGET_FPS:", TARGET_FPS)
    print("[INFO] PLAYERS_PARQUET:", PLAYERS_PARQUET)
    print("[INFO] BALL_PARQUET:", BALL_PARQUET)
    print("[INFO] PLAYER_INSERT_CHUNKSIZE:", PLAYER_INSERT_CHUNKSIZE)
    print("[INFO] BALL_INSERT_CHUNKSIZE:", BALL_INSERT_CHUNKSIZE)

    upsert_match()
    cleanup_existing_match_rows()
    upsert_players_from_players_db()
    upsert_track_identity()
    ingest_ball_positions()
    ingest_player_positions_downsampled()

    print("[OK] Ingestion complete.")


if __name__ == "__main__":
    main()
# # src/db_ingest.py
# from __future__ import annotations

# import os
# import numpy as np
# import pandas as pd
# from sqlalchemy import create_engine, text

# # -------------------------
# # ENV / CONFIG
# # -------------------------

# DB_URL = os.getenv(
#     "DB_URL",
#     "postgresql+psycopg2://piccolo:piccolo_pass@localhost:5432/football_vision"
# )

# MATCH_ID = os.getenv("MATCH_ID", "match_001")
# VIDEO_PATH = os.getenv("VIDEO_PATH", "data/raw/input.mp4")

# FPS = float(os.getenv("FPS", "25.0"))

# TARGET_FPS = float(os.getenv("TARGET_FPS", "10.0"))
# DOWNSAMPLE_EVERY_N_FRAMES = max(1, int(round(FPS / TARGET_FPS)))

# PLAYERS_PARQUET = os.getenv("PLAYERS_PARQUET", os.getenv("PLAYERS_PARQUET_PATH", "data/processed/players.parquet"))
# BALL_PARQUET = os.getenv("BALL_PARQUET", os.getenv("BALL_TRACK_PARQUET_PATH", "data/processed/ball_track_day9.parquet"))

# IDENTITY_PARQUET = os.getenv("IDENTITY_OUTPUT_PATH", f"data/processed/identity_{MATCH_ID}.parquet")
# ALT_IDENTITY_PARQUET = os.getenv("ALT_IDENTITY_PARQUET", f"data/processed/identity_{MATCH_ID}.parquet")
# ALT2_IDENTITY_PARQUET = os.getenv("ALT2_IDENTITY_PARQUET", "data/processed/identity_match_001.parquet")

# PLAYERS_DB_PARQUET = os.getenv("PLAYERS_DB_PATH", os.getenv("PLAYERS_DB_PARQUET", "data/processed/players_db.parquet"))

# engine = create_engine(DB_URL, pool_pre_ping=True)


# def _pick_identity_path() -> str:
#     for p in [IDENTITY_PARQUET, ALT_IDENTITY_PARQUET, ALT2_IDENTITY_PARQUET]:
#         if p and os.path.exists(p):
#             return p
#     return ""


# def upsert_match():
#     with engine.begin() as conn:
#         conn.execute(
#             text("""
#                 INSERT INTO matches (match_id, video_path, fps)
#                 VALUES (:match_id, :video_path, :fps)
#                 ON CONFLICT (match_id) DO UPDATE SET
#                   video_path = EXCLUDED.video_path,
#                   fps = EXCLUDED.fps
#             """),
#             {"match_id": MATCH_ID, "video_path": VIDEO_PATH, "fps": FPS},
#         )


# def cleanup_existing_match_rows():
#     """
#     Make reruns for the same match_id overwrite previous analytics instead of duplicating.
#     """
#     with engine.begin() as conn:
#         conn.execute(text("DELETE FROM track_identity WHERE match_id = :match_id"), {"match_id": MATCH_ID})
#         conn.execute(text("DELETE FROM player_positions WHERE match_id = :match_id"), {"match_id": MATCH_ID})
#         conn.execute(text("DELETE FROM ball_positions WHERE match_id = :match_id"), {"match_id": MATCH_ID})
#     print(f"[OK] Cleared old analytics rows for match_id={MATCH_ID}")


# def upsert_players_from_players_db():
#     """
#     players_db.parquet may contain:
#       player_id, embedding (+ optional name/team/phone/jersey)

#     We upsert into players table where possible.
#     """
#     if not os.path.exists(PLAYERS_DB_PARQUET):
#         print("[WARN] players_db.parquet not found; skipping players upsert.")
#         return

#     db = pd.read_parquet(PLAYERS_DB_PARQUET)
#     if "player_id" not in db.columns:
#         print("[WARN] players_db.parquet missing player_id; skipping.")
#         return

#     if "name" not in db.columns:
#         db["name"] = None
#     if "jersey" not in db.columns:
#         db["jersey"] = None
#     if "team" not in db.columns:
#         db["team"] = None
#     if "phone" not in db.columns:
#         db["phone"] = None

#     rows = db[["player_id", "name", "jersey", "team", "phone"]].drop_duplicates("player_id")

#     with engine.begin() as conn:
#         for r in rows.itertuples(index=False):
#             conn.execute(
#                 text("""
#                     INSERT INTO players (player_id, name, jersey, team, phone)
#                     VALUES (:player_id, :name, :jersey, :team, :phone)
#                     ON CONFLICT (player_id) DO UPDATE SET
#                       name = COALESCE(EXCLUDED.name, players.name),
#                       jersey = COALESCE(EXCLUDED.jersey, players.jersey),
#                       team = COALESCE(EXCLUDED.team, players.team),
#                       phone = COALESCE(EXCLUDED.phone, players.phone)
#                 """),
#                 {
#                     "player_id": int(r.player_id),
#                     "name": None if pd.isna(r.name) else str(r.name),
#                     "jersey": None if pd.isna(r.jersey) else str(r.jersey),
#                     "team": None if pd.isna(r.team) else str(r.team),
#                     "phone": None if pd.isna(r.phone) else str(r.phone),
#                 },
#             )


# def upsert_track_identity():
#     """
#     Loads identity parquet and upserts track_identity(match_id, track_id) -> player_id
#     Expected columns:
#       track_id, player_id, score (+ optional id_method, match_id)
#     """
#     id_path = _pick_identity_path()
#     if not id_path:
#         print("[WARN] No identity parquet found; skipping track_identity upsert.")
#         return

#     ident = pd.read_parquet(id_path)

#     if ident.empty:
#         print("[WARN] Identity parquet is empty; skipping track_identity upsert.")
#         return

#     if "match_id" not in ident.columns:
#         ident["match_id"] = MATCH_ID
#     if "id_method" not in ident.columns:
#         ident["id_method"] = "face"
#     if "score" not in ident.columns:
#         ident["score"] = None

#     ident = ident.dropna(subset=["player_id"])
#     if ident.empty:
#         print("[WARN] Identity parquet has no assigned player_id rows; skipping track_identity upsert.")
#         return

#     ident = ident[["match_id", "track_id", "player_id", "id_method", "score"]]

#     with engine.begin() as conn:
#         for r in ident.itertuples(index=False):
#             conn.execute(
#                 text("""
#                     INSERT INTO track_identity (match_id, track_id, player_id, id_method, score)
#                     VALUES (:match_id, :track_id, :player_id, :id_method, :score)
#                     ON CONFLICT (match_id, track_id) DO UPDATE SET
#                       player_id = EXCLUDED.player_id,
#                       id_method = EXCLUDED.id_method,
#                       score = EXCLUDED.score
#                 """),
#                 {
#                     "match_id": str(r.match_id),
#                     "track_id": int(r.track_id),
#                     "player_id": int(r.player_id),
#                     "id_method": None if pd.isna(r.id_method) else str(r.id_method),
#                     "score": None if pd.isna(r.score) else float(r.score),
#                 },
#             )

#     print(f"[OK] Upserted track_identity from: {id_path}")


# def ingest_ball_positions():
#     """
#     Reads ball track parquet and inserts into ball_positions.
#     Expected cols:
#       frame_id, timestamp_s, cx, cy, conf, status
#     """
#     if not os.path.exists(BALL_PARQUET):
#         raise FileNotFoundError(BALL_PARQUET)

#     ball = pd.read_parquet(BALL_PARQUET).copy()

#     if ball.empty:
#         print("[WARN] ball parquet is empty; skipping ball_positions insert.")
#         return

#     if "timestamp_s" not in ball.columns:
#         raise ValueError("ball parquet must contain timestamp_s")

#     if "cx" in ball.columns:
#         ball = ball.rename(columns={"cx": "x"})
#     if "cy" in ball.columns:
#         ball = ball.rename(columns={"cy": "y"})

#     ball["t_ms"] = (ball["timestamp_s"] * 1000).round().astype("int64")
#     ball["match_id"] = MATCH_ID

#     if "conf" not in ball.columns:
#         ball["conf"] = None
#     if "status" not in ball.columns:
#         ball["status"] = None

#     out = ball[["match_id", "t_ms", "frame_id", "x", "y", "conf", "status"]].copy()

#     with engine.begin() as conn:
#         out.to_sql("ball_positions", conn, if_exists="append", index=False, method="multi")

#     print(f"[OK] Inserted ball_positions rows: {len(out):,}")


# def ingest_player_positions_downsampled():
#     """
#     Reads players.parquet and inserts downsampled positions into player_positions.

#     Expected players.parquet cols:
#       frame_id, timestamp_s, track_id, x1,y1,x2,y2, conf
#     """
#     if not os.path.exists(PLAYERS_PARQUET):
#         raise FileNotFoundError(PLAYERS_PARQUET)

#     players = pd.read_parquet(PLAYERS_PARQUET).copy()

#     if players.empty:
#         print("[WARN] players parquet is empty; skipping player_positions insert.")
#         return

#     required = {"frame_id", "timestamp_s", "track_id", "x1", "y1", "x2", "y2"}
#     missing = required - set(players.columns)
#     if missing:
#         raise ValueError(f"players.parquet missing columns: {missing}")

#     id_path = _pick_identity_path()
#     if id_path:
#         ident = pd.read_parquet(id_path)
#         if not ident.empty and "track_id" in ident.columns and "player_id" in ident.columns:
#             ident_small = ident[["track_id", "player_id"]].drop_duplicates("track_id")
#             players = players.merge(ident_small, on="track_id", how="left")
#         else:
#             players["player_id"] = np.nan
#     else:
#         players["player_id"] = np.nan

#     players["x"] = (players["x1"] + players["x2"]) / 2.0
#     players["y"] = (players["y1"] + players["y2"]) / 2.0
#     players["w"] = (players["x2"] - players["x1"])
#     players["h"] = (players["y2"] - players["y1"])

#     players["t_ms"] = (players["timestamp_s"] * 1000).round().astype("int64")
#     players["match_id"] = MATCH_ID

#     players = players[players["frame_id"] % DOWNSAMPLE_EVERY_N_FRAMES == 0].copy()

#     if "conf" not in players.columns:
#         players["conf"] = None

#     out = players[
#         ["match_id", "t_ms", "frame_id", "player_id", "track_id", "x", "y", "w", "h", "conf"]
#     ].copy()

#     with engine.begin() as conn:
#         out.to_sql("player_positions", conn, if_exists="append", index=False, method="multi")

#     print(f"[OK] Inserted player_positions rows (downsampled): {len(out):,}")
#     print(f"[INFO] Downsample every N frames = {DOWNSAMPLE_EVERY_N_FRAMES} (target {TARGET_FPS} fps)")


# def main():
#     print("[INFO] DB_URL:", DB_URL)
#     print("[INFO] MATCH_ID:", MATCH_ID)
#     print("[INFO] VIDEO_PATH:", VIDEO_PATH)
#     print("[INFO] FPS:", FPS, "TARGET_FPS:", TARGET_FPS)
#     print("[INFO] PLAYERS_PARQUET:", PLAYERS_PARQUET)
#     print("[INFO] BALL_PARQUET:", BALL_PARQUET)

#     upsert_match()
#     cleanup_existing_match_rows()
#     upsert_players_from_players_db()
#     upsert_track_identity()
#     ingest_ball_positions()
#     ingest_player_positions_downsampled()

#     print("[OK] Ingestion complete.")


# if __name__ == "__main__":
#     main()

# src/export_player_faces_db.py
from __future__ import annotations

import os
import pandas as pd
from sqlalchemy import create_engine, text

DB_URL = os.getenv("DB_URL") or os.getenv("DB_DSN")
PLAYERS_DB_PATH = os.getenv("PLAYERS_DB_PATH", "data/processed/players_db.parquet")

engine = create_engine(DB_URL, pool_pre_ping=True)

def main():
    with engine.begin() as conn:
        rows = conn.execute(
            text(
                """
                SELECT player_id, embedding, image_path, det_score, blur_score, created_at
                FROM player_faces
                ORDER BY player_id, created_at
                """
            )
        ).mappings().all()

    if not rows:
        print("[WARN] No player_faces rows found.")
        return

    df = pd.DataFrame(rows)
    df.to_parquet(PLAYERS_DB_PATH, index=False)
    print(f"[OK] Wrote {len(df):,} rows -> {PLAYERS_DB_PATH}")

if __name__ == "__main__":
    main()
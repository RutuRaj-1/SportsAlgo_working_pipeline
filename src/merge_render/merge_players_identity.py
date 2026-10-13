# src/merge_players_identity.py
from __future__ import annotations

import os
from pathlib import Path
import pandas as pd

MATCH_ID = os.getenv("MATCH_ID", "match_001")

PLAYERS_PARQUET_PATH = os.getenv("PLAYERS_PARQUET_PATH", "data/processed/players.parquet")
IDENTITY_OUTPUT_PATH = os.getenv("IDENTITY_OUTPUT_PATH", f"data/processed/identity_{MATCH_ID}.parquet")
MERGED_IDENTITY_OUTPUT_PATH = os.getenv(
    "MERGED_IDENTITY_OUTPUT_PATH",
    f"data/processed/merged_identity_{MATCH_ID}.parquet"
)
PLAYERS_DB_PATH = os.getenv("PLAYERS_DB_PATH", "data/processed/players_db.parquet")


def main():
    if not os.path.exists(PLAYERS_PARQUET_PATH):
        raise FileNotFoundError(f"PLAYERS_PARQUET_PATH not found: {PLAYERS_PARQUET_PATH}")
    if not os.path.exists(IDENTITY_OUTPUT_PATH):
        raise FileNotFoundError(f"IDENTITY_OUTPUT_PATH not found: {IDENTITY_OUTPUT_PATH}")

    players = pd.read_parquet(PLAYERS_PARQUET_PATH)
    ident = pd.read_parquet(IDENTITY_OUTPUT_PATH)

    if ident.empty:
        print("[WARN] identity parquet is empty")
        Path(MERGED_IDENTITY_OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)
        ident.to_parquet(MERGED_IDENTITY_OUTPUT_PATH, index=False)
        print(f"[OK] Wrote empty merged identity -> {MERGED_IDENTITY_OUTPUT_PATH}")
        return

    # Track-level metadata from players parquet
    track_meta = (
        players.groupby("track_id")
        .agg(
            first_frame=("frame_id", "min"),
            last_frame=("frame_id", "max"),
            n_rows=("track_id", "size"),
            mean_x=("cx", "mean") if "cx" in players.columns else ("x1", "mean"),
            mean_y=("cy", "mean") if "cy" in players.columns else ("y1", "mean"),
        )
        .reset_index()
    )

    merged = ident.merge(track_meta, on="track_id", how="left")

    # optional player metadata from parquet DB
    if os.path.exists(PLAYERS_DB_PATH):
        pdb = pd.read_parquet(PLAYERS_DB_PATH)
        meta_cols = [c for c in ["player_id", "name", "team", "phone"] if c in pdb.columns]
        if "player_id" in meta_cols and len(meta_cols) > 1:
            player_meta = pdb[meta_cols].drop_duplicates("player_id")
            merged = merged.merge(player_meta, on="player_id", how="left")

    Path(MERGED_IDENTITY_OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(MERGED_IDENTITY_OUTPUT_PATH, index=False)

    print(f"[OK] Wrote merged identity -> {MERGED_IDENTITY_OUTPUT_PATH}")
    print(f"[INFO] rows: {len(merged):,}")


if __name__ == "__main__":
    main()

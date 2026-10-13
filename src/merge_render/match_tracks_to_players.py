# src/match_tracks_to_players.py
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

MATCH_ID = os.getenv("MATCH_ID", "match_001")
PLAYERS_DB_PATH = os.getenv("PLAYERS_DB_PATH", "data/processed/players_db.parquet")
TRACK_FACE_EMBEDDINGS_PATH = os.getenv(
    "TRACK_FACE_EMBEDDINGS_PATH",
    f"data/processed/track_face_embeddings_{MATCH_ID}.parquet"
)
IDENTITY_OUTPUT_PATH = os.getenv(
    "IDENTITY_OUTPUT_PATH",
    f"data/processed/identity_{MATCH_ID}.parquet"
)
PLAYERS_PARQUET_PATH = os.getenv(
    "PLAYERS_PARQUET_PATH",
    os.getenv("PLAYERS_PARQUET", "data/processed/players.parquet"),
)

SIM_THRESH = float(os.getenv("IDENTITY_SIM_THRESH", "0.60"))
OUTLIER_IQR_MULT = float(os.getenv("IDENTITY_OUTLIER_IQR_MULT", "1.5"))


def l2_normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n <= 1e-12:
        return v
    return v / n


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = l2_normalize(a)
    b = l2_normalize(b)
    return float(np.dot(a, b))


def reject_outlier_embeddings(embeddings, iqr_mult=1.5):
    """IQR filter: drop embeddings far from centroid."""
    if len(embeddings) < 3:
        return embeddings

    arr = np.stack(embeddings, axis=0)
    centroid = l2_normalize(arr.mean(axis=0))

    dists = [1.0 - cosine_sim(e, centroid) for e in embeddings]
    q1 = np.percentile(dists, 25)
    q3 = np.percentile(dists, 75)
    iqr = q3 - q1
    upper = q3 + iqr_mult * iqr

    kept = [e for e, d in zip(embeddings, dists) if d <= upper]
    if len(kept) < 2:
        return embeddings
    return kept


def pairwise_best_score(track_embs, player_embs, track_qualities=None):
    """Best-of-NxM pairwise cosine sim, weighted by detection quality."""
    best = -1.0
    for i, te in enumerate(track_embs):
        tw = track_qualities[i] if track_qualities else 1.0
        for pe in player_embs:
            score = cosine_sim(te, pe)
            weighted = score * tw
            if weighted > best:
                best = weighted
    return best


def get_track_frame_ranges(players_parquet_path):
    if not os.path.exists(players_parquet_path):
        return {}
    df = pd.read_parquet(players_parquet_path, columns=["track_id", "frame_id"])
    ranges = {}
    for tid, g in df.groupby("track_id"):
        ranges[int(tid)] = (int(g["frame_id"].min()), int(g["frame_id"].max()))
    return ranges


def resolve_temporal_conflicts(candidates, track_ranges):
    """Greedy: sort by score, block same player from overlapping tracks."""
    candidates = sorted(candidates, key=lambda c: c["score"], reverse=True)

    assigned_ranges = {}  # player_id -> list of (min_frame, max_frame)
    result = []

    for c in candidates:
        pid = c["player_id"]
        tid = c["track_id"]
        tid_range = track_ranges.get(tid)

        if tid_range is None:
            result.append(c)
            continue

        # check overlap with already-assigned tracks for this player
        conflict = False
        for existing in assigned_ranges.get(pid, []):
            if tid_range[0] <= existing[1] and existing[0] <= tid_range[1]:
                conflict = True
                break

        if not conflict:
            result.append(c)
            assigned_ranges.setdefault(pid, []).append(tid_range)

    return result




def main():
    Path(IDENTITY_OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)

    if not os.path.exists(PLAYERS_DB_PATH):
        print(f"[WARN] PLAYERS_DB_PATH not found: {PLAYERS_DB_PATH}")
        pd.DataFrame(columns=["match_id", "track_id", "player_id", "score", "id_method"]).to_parquet(
            IDENTITY_OUTPUT_PATH, index=False
        )
        print(f"[OK] Wrote empty identity parquet -> {IDENTITY_OUTPUT_PATH}")
        return

    if not os.path.exists(TRACK_FACE_EMBEDDINGS_PATH):
        print(f"[WARN] TRACK_FACE_EMBEDDINGS_PATH not found: {TRACK_FACE_EMBEDDINGS_PATH}")
        pd.DataFrame(columns=["match_id", "track_id", "player_id", "score", "id_method"]).to_parquet(
            IDENTITY_OUTPUT_PATH, index=False
        )
        print(f"[OK] Wrote empty identity parquet -> {IDENTITY_OUTPUT_PATH}")
        return

    players_df = pd.read_parquet(PLAYERS_DB_PATH)
    track_df = pd.read_parquet(TRACK_FACE_EMBEDDINGS_PATH)

    if players_df.empty:
        print("[WARN] players_db parquet is empty")
        pd.DataFrame(columns=["match_id", "track_id", "player_id", "score", "id_method"]).to_parquet(
            IDENTITY_OUTPUT_PATH, index=False
        )
        print(f"[OK] Wrote empty identity parquet -> {IDENTITY_OUTPUT_PATH}")
        return

    if track_df.empty:
        print("[WARN] track face embeddings parquet is empty")
        pd.DataFrame(columns=["match_id", "track_id", "player_id", "score", "id_method"]).to_parquet(
            IDENTITY_OUTPUT_PATH, index=False
        )
        print(f"[OK] Wrote empty identity parquet -> {IDENTITY_OUTPUT_PATH}")
        return

    if "player_id" not in players_df.columns or "embedding" not in players_df.columns:
        raise ValueError("players_db parquet must contain player_id and embedding")

    if "track_id" not in track_df.columns or "embedding" not in track_df.columns:
        raise ValueError("track embeddings parquet must contain track_id and embedding")

    # Build player embedding groups (multiple per player for pairwise)
    player_groups = {}
    for player_id, g in players_df.groupby("player_id"):
        embs = [np.asarray(e, dtype=np.float32).reshape(-1) for e in g["embedding"].tolist()]
        embs = [l2_normalize(e) for e in embs if e.size > 0]
        if embs:
            player_groups[int(player_id)] = embs

    # Build track embedding groups with outlier rejection
    track_groups = {}
    track_qualities = {}
    total_rejected = 0
    for track_id, g in track_df.groupby("track_id"):
        embs = [np.asarray(e, dtype=np.float32).reshape(-1) for e in g["embedding"].tolist()]
        embs = [l2_normalize(e) for e in embs if e.size > 0]

        before_count = len(embs)
        embs = reject_outlier_embeddings(embs, iqr_mult=OUTLIER_IQR_MULT)
        total_rejected += before_count - len(embs)

        if len(embs) < 2:
            continue

        # Quality weights: det_score * blur_score (normalized)
        qualities = None
        if "det_score" in g.columns and "blur_score" in g.columns:
            det_scores = g["det_score"].tolist()[:len(embs)]
            blur_scores = g["blur_score"].tolist()[:len(embs)]
            qualities = [float(d) for d in det_scores]

        track_groups[int(track_id)] = embs
        track_qualities[int(track_id)] = qualities

    print(f"[INFO] Player groups: {len(player_groups)}")
    print(f"[INFO] Track groups (after outlier rejection): {len(track_groups)}")
    print(f"[INFO] Outlier embeddings rejected: {total_rejected}")

    # Pairwise best-pair matching
    candidates = []
    for tid, t_embs in track_groups.items():
        best_player = None
        best_score = -1.0

        t_quals = track_qualities.get(tid)

        for pid, p_embs in player_groups.items():
            score = pairwise_best_score(t_embs, p_embs, t_quals)
            if score > best_score:
                best_score = score
                best_player = pid

        if best_player is not None and best_score >= SIM_THRESH:
            candidates.append({
                "match_id": MATCH_ID,
                "track_id": tid,
                "player_id": best_player,
                "score": best_score,
                "id_method": "face",
            })

    print(f"[INFO] Candidates above threshold ({SIM_THRESH}): {len(candidates)}")

    # Temporal conflict resolution
    track_ranges = get_track_frame_ranges(PLAYERS_PARQUET_PATH)
    assignments = resolve_temporal_conflicts(candidates, track_ranges)

    conflicts_removed = len(candidates) - len(assignments)
    if conflicts_removed > 0:
        print(f"[INFO] Temporal conflicts removed: {conflicts_removed}")

    out = pd.DataFrame(assignments)
    out.to_parquet(IDENTITY_OUTPUT_PATH, index=False)

    print(f"[OK] Wrote {len(out):,} assignments -> {IDENTITY_OUTPUT_PATH}")
    if not out.empty:
        # Summary by player
        for pid, g in out.groupby("player_id"):
            print(f"  Player {pid}: {len(g)} tracks, best score {g['score'].max():.3f}")


if __name__ == "__main__":
    main()

# from __future__ import annotations

# import os
# from pathlib import Path

# import numpy as np
# import pandas as pd

# MATCH_ID = os.getenv("MATCH_ID", "match_001")
# PLAYERS_DB_PATH = os.getenv("PLAYERS_DB_PATH", "data/processed/players_db.parquet")
# TRACK_FACE_EMBEDDINGS_PATH = os.getenv(
#     "TRACK_FACE_EMBEDDINGS_PATH",
#     f"data/processed/track_face_embeddings_{MATCH_ID}.parquet"
# )
# IDENTITY_OUTPUT_PATH = os.getenv(
#     "IDENTITY_OUTPUT_PATH",
#     f"data/processed/identity_{MATCH_ID}.parquet"
# )

# SIM_THRESH = float(os.getenv("IDENTITY_SIM_THRESH", "0.60"))
# TOP_K_PER_TRACK = int(os.getenv("IDENTITY_TOP_K_PER_TRACK", "1"))


# def l2_normalize(v: np.ndarray) -> np.ndarray:
#     n = np.linalg.norm(v)
#     if n <= 1e-12:
#         return v
#     return v / n


# def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
#     a = l2_normalize(a)
#     b = l2_normalize(b)
#     return float(np.dot(a, b))


# def mean_embedding(emb_list) -> np.ndarray:
#     arr = np.array(emb_list, dtype=np.float32)
#     if arr.ndim == 1:
#         return l2_normalize(arr)
#     return l2_normalize(arr.mean(axis=0))


# def main():
#     if not os.path.exists(PLAYERS_DB_PATH):
#         raise FileNotFoundError(f"PLAYERS_DB_PATH not found: {PLAYERS_DB_PATH}")
#     if not os.path.exists(TRACK_FACE_EMBEDDINGS_PATH):
#         raise FileNotFoundError(f"TRACK_FACE_EMBEDDINGS_PATH not found: {TRACK_FACE_EMBEDDINGS_PATH}")

#     players_df = pd.read_parquet(PLAYERS_DB_PATH)
#     track_df = pd.read_parquet(TRACK_FACE_EMBEDDINGS_PATH)

#     if players_df.empty:
#         raise RuntimeError("players_db parquet is empty")
#     if track_df.empty:
#         raise RuntimeError("track face embeddings parquet is empty")

#     if "player_id" not in players_df.columns or "embedding" not in players_df.columns:
#         raise ValueError("players_db parquet must contain player_id and embedding")

#     if "track_id" not in track_df.columns or "embedding" not in track_df.columns:
#         raise ValueError("track embeddings parquet must contain track_id and embedding")

#     # --- Build player prototypes ---
#     player_prototypes = []
#     for player_id, g in players_df.groupby("player_id"):
#         emb = mean_embedding(g["embedding"].tolist())
#         player_prototypes.append(
#             {
#                 "player_id": int(player_id),
#                 "embedding": emb,
#             }
#         )

#     # --- Build track prototypes ---
#     track_prototypes = []
#     for track_id, g in track_df.groupby("track_id"):
#         emb = mean_embedding(g["embedding"].tolist())
#         track_prototypes.append(
#             {
#                 "track_id": int(track_id),
#                 "embedding": emb,
#                 "n_embeddings": int(len(g)),
#             }
#         )

#     assignments = []
#     for t in track_prototypes:
#         best_player = None
#         best_score = -1.0

#         for p in player_prototypes:
#             score = cosine_sim(t["embedding"], p["embedding"])
#             if score > best_score:
#                 best_score = score
#                 best_player = p["player_id"]

#         if best_player is not None and best_score >= SIM_THRESH:
#             assignments.append(
#                 {
#                     "match_id": MATCH_ID,
#                     "track_id": int(t["track_id"]),
#                     "player_id": int(best_player),
#                     "score": float(best_score),
#                     "id_method": "face",
#                     "n_embeddings": int(t["n_embeddings"]),
#                 }
#             )

#     out = pd.DataFrame(assignments)
#     Path(IDENTITY_OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)
#     out.to_parquet(IDENTITY_OUTPUT_PATH, index=False)

#     print(f"[OK] Wrote {len(out):,} assignments -> {IDENTITY_OUTPUT_PATH}")
#     if not out.empty:
#         print(out.sort_values("score", ascending=False).head(20))


# if __name__ == "__main__":
#     main()

# # src/match_tracks_to_players.py
# from __future__ import annotations

# import os
# import numpy as np
# import pandas as pd
# import psycopg2
# from psycopg2.extras import RealDictCursor

# DB_DSN = os.getenv("DB_DSN", "postgres://piccolo:piccolo_pass@localhost:5432/football_vision")
# MATCH_ID = os.getenv("MATCH_ID", "match_001")

# TRACK_EMB_PARQUET = os.getenv(
#     "TRACK_EMB_PARQUET",
#     f"data/processed/track_face_embeddings_{MATCH_ID}.parquet"
# )

# # Tune threshold based on your data (buffalo_l usually ~0.45-0.60 practical)
# MIN_SIM = float(os.getenv("MIN_SIM", "0.52"))

# def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
#     a = a / (np.linalg.norm(a) + 1e-12)
#     b = b / (np.linalg.norm(b) + 1e-12)
#     return float(np.dot(a, b))

# def load_enrolled_faces():
#     """
#     Returns:
#       player_ids: list[int]
#       face_embs: dict[player_id] -> np.ndarray shape (K,512)
#     """
#     with psycopg2.connect(DB_DSN) as conn:
#         with conn.cursor(cursor_factory=RealDictCursor) as cur:
#             cur.execute("""
#                 SELECT pf.player_id, pf.embedding
#                 FROM player_faces pf
#                 JOIN players p ON p.player_id = pf.player_id
#             """)
#             rows = cur.fetchall()

#     by_player = {}
#     for r in rows:
#         pid = int(r["player_id"])
#         emb = np.array(r["embedding"], dtype=np.float32).reshape(-1)
#         if emb.size != 512:
#             continue
#         by_player.setdefault(pid, []).append(emb)

#     by_player = {pid: np.stack(v, axis=0) for pid, v in by_player.items() if len(v) > 0}
#     return by_player

# def load_track_embeddings():
#     df = pd.read_parquet(TRACK_EMB_PARQUET)
#     if "match_id" not in df.columns:
#         df["match_id"] = MATCH_ID
#     if "embedding" not in df.columns:
#         raise ValueError("track embedding parquet must have column 'embedding' (list of 512 floats)")
#     if "track_id" not in df.columns:
#         raise ValueError("track embedding parquet must have column 'track_id'")
#     # allow multiple rows per track
#     return df[["match_id", "track_id", "embedding"]].copy()

# def assign_tracks_to_players(track_df: pd.DataFrame, enrolled: dict[int, np.ndarray]):
#     """
#     For each track_id, compute best similarity across:
#       track embeddings (multi-sample) x player gallery embeddings (multi-sample)
#     """
#     results = []

#     # group track embeddings
#     for (match_id, track_id), g in track_df.groupby(["match_id", "track_id"]):
#         track_embs = []
#         for e in g["embedding"].tolist():
#             emb = np.array(e, dtype=np.float32).reshape(-1)
#             if emb.size == 512:
#                 track_embs.append(emb)
#         if not track_embs:
#             continue
#         track_embs = np.stack(track_embs, axis=0)

#         best_pid = None
#         best_score = -1.0

#         for pid, gallery in enrolled.items():
#             # best-of scoring: max over all pairs
#             # (fast enough for MVP; optimize later if needed)
#             score = -1.0
#             for te in track_embs:
#                 for ge in gallery:
#                     s = cosine_sim(te, ge)
#                     if s > score:
#                         score = s
#             if score > best_score:
#                 best_score = score
#                 best_pid = pid

#         if best_pid is not None and best_score >= MIN_SIM:
#             results.append({
#                 "match_id": str(match_id),
#                 "track_id": int(track_id),
#                 "player_id": int(best_pid),
#                 "id_method": "face_enroll",
#                 "score": float(best_score),
#             })

#     return pd.DataFrame(results)

# def upsert_track_identity(df: pd.DataFrame):
#     if df.empty:
#         print("[WARN] No assignments above threshold.")
#         return

#     with psycopg2.connect(DB_DSN) as conn:
#         with conn.cursor() as cur:
#             for r in df.itertuples(index=False):
#                 cur.execute(
#                     """
#                     INSERT INTO track_identity (match_id, track_id, player_id, id_method, score)
#                     VALUES (%s, %s, %s, %s, %s)
#                     ON CONFLICT (match_id, track_id) DO UPDATE SET
#                       player_id = EXCLUDED.player_id,
#                       id_method = EXCLUDED.id_method,
#                       score = EXCLUDED.score
#                     """,
#                     (r.match_id, r.track_id, r.player_id, r.id_method, r.score)
#                 )
#         conn.commit()

#     print(f"[OK] Upserted {len(df)} track_identity rows for {MATCH_ID}")

# def main():
#     if not os.path.exists(TRACK_EMB_PARQUET):
#         raise FileNotFoundError(f"Missing: {TRACK_EMB_PARQUET}")

#     enrolled = load_enrolled_faces()
#     print(f"[INFO] Enrolled players with faces: {len(enrolled)}")

#     track_df = load_track_embeddings()
#     print(f"[INFO] Track embedding rows: {len(track_df)}")

#     assigned = assign_tracks_to_players(track_df, enrolled)
#     print(f"[INFO] Assigned tracks: {len(assigned)} (MIN_SIM={MIN_SIM})")

#     upsert_track_identity(assigned)

# if __name__ == "__main__":
#     main()

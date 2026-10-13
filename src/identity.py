# src/identity.py
"""
Identity pipeline: map (match_id, track_id) -> player_id via face embeddings.

Flow:
1) Load players.parquet (player tracks per frame).
2) Sample frames per track_id and extract upper-body / head crops.
3) Run InsightFace (FaceAnalysis) to detect faces and get embeddings.
4) Average embeddings per track_id -> canonical track embedding.
5) Match track embeddings against global players DB:
   - If sim >= threshold -> existing player_id
   - Else -> create new player_id
6) Save assignments and updated players DB.
"""

import os
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np
import pandas as pd

from src.config import (
    VIDEO_PATH,
    PLAYERS_PARQUET_PATH,
    MATCH_ID,
    PLAYERS_DB_PATH,
    IDENTITY_OUTPUT_PATH,
    IDENTITY_FRAME_STRIDE,
    IDENTITY_MAX_SAMPLES_PER_TRACK,
    IDENTITY_SIM_THRESH,
)

# -----------------------------
# InsightFace global instance
# -----------------------------

# ctx_id = 0  -> GPU (if available)
# ctx_id = -1 -> CPU
INSIGHTFACE_CTX_ID = 0
INSIGHTFACE_DET_SIZE = (640, 640)

_FACE_APP = None


def get_face_app():
    """
    Lazily initialize and return the global InsightFace FaceAnalysis app.
    """
    global _FACE_APP
    if _FACE_APP is None:
        from insightface.app import FaceAnalysis

        _FACE_APP = FaceAnalysis(name="buffalo_l")  # good default ArcFace model
        _FACE_APP.prepare(ctx_id=INSIGHTFACE_CTX_ID, det_size=INSIGHTFACE_DET_SIZE)
        print("[INFO] Initialized InsightFace FaceAnalysis (buffalo_l)")
    return _FACE_APP


# -----------------------------
# Face detection + embedding
# -----------------------------

def detect_faces_bboxes(image: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """
    Detect faces in a BGR image using InsightFace.

    Args:
        image: BGR image (crop) as np.ndarray.

    Returns:
        List of (x1, y1, x2, y2) face bounding boxes in image coordinates.
    """
    app = get_face_app()
    faces = app.get(image)  # InsightFace expects BGR

    bboxes: List[Tuple[int, int, int, int]] = []
    for f in faces:
        x1, y1, x2, y2 = f.bbox.astype(int)
        bboxes.append((x1, y1, x2, y2))

    return bboxes


def embed_face(image: np.ndarray) -> Optional[np.ndarray]:
    """
    Get a face embedding for the most prominent face in the cropped image.

    Args:
        image: BGR face image (or small region that contains a face).

    Returns:
        1D numpy array embedding (e.g., 512-dim, L2-normalized) or None if no face.
    """
    app = get_face_app()
    faces = app.get(image)
    if not faces:
        return None

    # Take the largest face in the crop (in case of noise)
    areas = []
    for f in faces:
        x1, y1, x2, y2 = f.bbox.astype(int)
        areas.append((x2 - x1) * (y2 - y1))
    best_idx = int(np.argmax(areas))
    best_face = faces[best_idx]

    emb = best_face.embedding  # usually 512-dim float32
    emb = np.array(emb, dtype=np.float32)
    norm = np.linalg.norm(emb)
    if norm > 0:
        emb = emb / norm
    return emb


# -----------------------------
# Players DB helpers
# -----------------------------

def load_players_db(path: str) -> Tuple[List[Dict], int]:
    """
    Load global players DB.

    Returns:
        players: list of dicts with keys {"player_id", "embedding"}.
        next_id: next integer player_id to assign if we need a new player.
    """
    if not os.path.exists(path):
        return [], 1

    df = pd.read_parquet(path)
    players: List[Dict] = []
    max_id = 0
    for row in df.itertuples(index=False):
        emb = np.array(row.embedding, dtype=np.float32)
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm
        players.append(
            {
                "player_id": int(row.player_id),
                "embedding": emb,
            }
        )
        max_id = max(max_id, int(row.player_id))

    return players, max_id + 1


def save_players_db(path: str, players: List[Dict]) -> None:
    """
    Save global players DB to parquet.
    """
    if not players:
        # nothing to save yet
        return

    player_ids = [p["player_id"] for p in players]
    embeddings = [p["embedding"].astype(float).tolist() for p in players]

    df = pd.DataFrame(
        {
            "player_id": player_ids,
            "embedding": embeddings,
        }
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_parquet(path, index=False)
    print(f"[OK] Saved players DB with {len(players)} players -> {path}")


def create_new_player(players: List[Dict], next_id: int, emb: np.ndarray) -> int:
    """
    Add a new player to the DB with the given embedding.
    Returns the new player_id.
    """
    emb = emb.astype(np.float32)
    norm = np.linalg.norm(emb)
    if norm > 0:
        emb = emb / norm

    players.append(
        {
            "player_id": int(next_id),
            "embedding": emb,
        }
    )
    return next_id


# -----------------------------
# Core identity pipeline
# -----------------------------

def compute_track_embeddings(
    cap: cv2.VideoCapture, players_df: pd.DataFrame
) -> Dict[int, np.ndarray]:
    """
    For each track_id, sample frames and compute a canonical face embedding.

    Returns:
        track_repr: dict track_id -> embedding (np.ndarray)
    """
    track_repr: Dict[int, np.ndarray] = {}

    # Group by track_id
    for track_id, df_track in players_df.groupby("track_id"):
        df_track = df_track.sort_values("frame_id").reset_index(drop=True)

        frame_ids = df_track["frame_id"].astype(int).unique().tolist()
        if not frame_ids:
            continue

        # Sample frames with given stride, up to max samples
        sample_frames = frame_ids[::IDENTITY_FRAME_STRIDE][:IDENTITY_MAX_SAMPLES_PER_TRACK]

        embeddings: List[np.ndarray] = []

        for frame_id in sample_frames:
            # Seek to frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ok, frame = cap.read()
            if not ok:
                continue

            row = df_track[df_track["frame_id"] == frame_id].iloc[0]
            x1, y1, x2, y2 = map(int, [row.x1, row.y1, row.x2, row.y2])

            # clip coords to frame bounds
            h_img, w_img = frame.shape[:2]
            x1c = max(0, min(w_img - 1, x1))
            x2c = max(0, min(w_img - 1, x2))
            y1c = max(0, min(h_img - 1, y1))
            y2c = max(0, min(h_img - 1, y2))

            if x2c <= x1c or y2c <= y1c:
                continue

            h = y2c - y1c

            # Crop upper part of the player box (head & shoulders region)
            y2_head = y1c + int(0.6 * h)
            y2_head = min(y2_head, h_img)
            player_crop = frame[y1c:y2_head, x1c:x2c]
            if player_crop.size == 0:
                continue

            # Detect faces in that crop
            faces = detect_faces_bboxes(player_crop)
            if not faces:
                continue

            # Pick the largest face
            areas = []
            for fx1, fy1, fx2, fy2 in faces:
                areas.append((fx2 - fx1) * (fy2 - fy1))
            best_idx = int(np.argmax(areas))
            fx1, fy1, fx2, fy2 = faces[best_idx]

            # Clip to crop bounds
            h_c, w_c = player_crop.shape[:2]
            fx1 = max(0, min(w_c - 1, fx1))
            fx2 = max(0, min(w_c - 1, fx2))
            fy1 = max(0, min(h_c - 1, fy1))
            fy2 = max(0, min(h_c - 1, fy2))
            if fx2 <= fx1 or fy2 <= fy1:
                continue

            face_img = player_crop[fy1:fy2, fx1:fx2]
            if face_img.size == 0:
                continue

            emb = embed_face(face_img)
            if emb is None or emb.size == 0:
                continue

            embeddings.append(emb)

        if not embeddings:
            # No usable faces for this track
            continue

        embs_arr = np.stack(embeddings, axis=0).astype(np.float32)
        mean_emb = embs_arr.mean(axis=0)
        norm = np.linalg.norm(mean_emb)
        if norm > 0:
            mean_emb = mean_emb / norm

        track_repr[int(track_id)] = mean_emb

    return track_repr


def assign_players_to_tracks(
    track_repr: Dict[int, np.ndarray],
    players_db: List[Dict],
    next_player_id: int,
    sim_thresh: float,
) -> Tuple[pd.DataFrame, List[Dict], int]:
    """
    For each track embedding, assign a player_id from the DB or create a new one.

    Returns:
        assignments_df: DataFrame with columns [match_id, track_id, player_id, score]
        updated_players_db
        updated_next_player_id
    """
    assignments = []

    for track_id, emb in track_repr.items():
        emb = emb.astype(np.float32)
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm

        best_sim = -1.0
        best_player_id: Optional[int] = None

        for p in players_db:
            sim = float(np.dot(emb, p["embedding"]))
            if sim > best_sim:
                best_sim = sim
                best_player_id = p["player_id"]

        if best_player_id is not None and best_sim >= sim_thresh:
            player_id = best_player_id
        else:
            # Create new player in DB
            player_id = create_new_player(players_db, next_player_id, emb)
            next_player_id += 1

        assignments.append(
            {
                "match_id": MATCH_ID,
                "track_id": int(track_id),
                "player_id": int(player_id),
                "score": float(best_sim),
            }
        )

    assignments_df = pd.DataFrame(assignments)
    return assignments_df, players_db, next_player_id


def run_identity():
    assert os.path.exists(PLAYERS_PARQUET_PATH), f"Missing {PLAYERS_PARQUET_PATH}"
    players_df = pd.read_parquet(PLAYERS_PARQUET_PATH)

    print(f"[INFO] Loaded players.parquet with {len(players_df):,} rows")

    cap = cv2.VideoCapture(VIDEO_PATH)
    assert cap.isOpened(), f"Video not opening: {VIDEO_PATH}"

    # 1) Compute per-track embeddings
    track_repr = compute_track_embeddings(cap, players_df)
    cap.release()

    print(f"[INFO] Got embeddings for {len(track_repr)} tracks")

    if not track_repr:
        print("[WARN] No track embeddings computed (faces not found).")
        return

    # 2) Load players DB
    players_db, next_player_id = load_players_db(PLAYERS_DB_PATH)
    print(f"[INFO] Loaded players DB with {len(players_db)} existing players; next_id={next_player_id}")

    # 3) Match tracks to players (or create new)
    assignments_df, players_db, next_player_id = assign_players_to_tracks(
        track_repr, players_db, next_player_id, IDENTITY_SIM_THRESH
    )

    # 4) Save outputs
    os.makedirs(os.path.dirname(IDENTITY_OUTPUT_PATH), exist_ok=True)
    assignments_df.to_parquet(IDENTITY_OUTPUT_PATH, index=False)
    print(f"[OK] Wrote {len(assignments_df):,} assignments -> {IDENTITY_OUTPUT_PATH}")

    save_players_db(PLAYERS_DB_PATH, players_db)


if __name__ == "__main__":
    run_identity()

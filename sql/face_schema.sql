-- sql/face_schema.sql

-- Add phone column to players (if not already)
ALTER TABLE players
ADD COLUMN IF NOT EXISTS phone TEXT;

-- Unique phone so we can upsert players by phone
CREATE UNIQUE INDEX IF NOT EXISTS players_phone_uidx
ON players (phone)
WHERE phone IS NOT NULL;

-- Store multiple embeddings per player for accuracy
CREATE TABLE IF NOT EXISTS player_faces (
  face_id BIGSERIAL PRIMARY KEY,
  player_id BIGINT REFERENCES players(player_id) ON DELETE CASCADE,
  embedding DOUBLE PRECISION[],        -- 512-d face embedding
  det_score DOUBLE PRECISION,
  blur_score DOUBLE PRECISION,
  source TEXT,                         -- 'enroll_web', 'enroll_admin', etc.
  image_path TEXT,                     -- optional: saved photo path
  created_at TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS player_faces_player_id_idx
ON player_faces(player_id);

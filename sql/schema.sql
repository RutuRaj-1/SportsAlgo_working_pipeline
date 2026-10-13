-- sql/schema.sql
-- Football Vision: Postgres + Timescale schema (video analytics friendly)
-- Uses BIGINT milliseconds (t_ms) as Timescale time dimension.

CREATE EXTENSION IF NOT EXISTS timescaledb;

-- -------------------------
-- Relational tables
-- -------------------------

CREATE TABLE IF NOT EXISTS matches (
  match_id   TEXT PRIMARY KEY,
  video_path TEXT,
  fps        DOUBLE PRECISION,
  created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS players (
  player_id  BIGINT PRIMARY KEY,
  name       TEXT,
  jersey     TEXT,
  created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS track_identity (
  match_id  TEXT   REFERENCES matches(match_id) ON DELETE CASCADE,
  track_id  BIGINT,
  player_id BIGINT REFERENCES players(player_id),
  id_method TEXT,
  score     DOUBLE PRECISION,
  PRIMARY KEY (match_id, track_id)
);

-- -------------------------
-- Time-series tables (Timescale hypertables)
-- -------------------------

-- Ball positions (can be per-frame or downsampled)
CREATE TABLE IF NOT EXISTS ball_positions (
  match_id TEXT REFERENCES matches(match_id) ON DELETE CASCADE,
  t_ms     BIGINT,                -- time in milliseconds (Timescale dimension)
  frame_id BIGINT,
  x        DOUBLE PRECISION,
  y        DOUBLE PRECISION,
  conf     DOUBLE PRECISION,
  status   TEXT
);

-- Player positions (recommend storing downsampled 5–10 fps for dashboard)
CREATE TABLE IF NOT EXISTS player_positions (
  match_id  TEXT REFERENCES matches(match_id) ON DELETE CASCADE,
  t_ms      BIGINT,               -- time in milliseconds (Timescale dimension)
  frame_id  BIGINT,
  player_id BIGINT REFERENCES players(player_id),
  track_id  BIGINT,
  x         DOUBLE PRECISION,
  y         DOUBLE PRECISION,
  w         DOUBLE PRECISION,
  h         DOUBLE PRECISION,
  conf      DOUBLE PRECISION
);

-- Turn into hypertables (safe if re-run)
SELECT create_hypertable('ball_positions',   't_ms', if_not_exists => TRUE);
SELECT create_hypertable('player_positions', 't_ms', if_not_exists => TRUE);

-- Useful indexes for dashboard queries
CREATE INDEX IF NOT EXISTS ball_positions_match_t_idx
  ON ball_positions (match_id, t_ms);

CREATE INDEX IF NOT EXISTS player_positions_match_player_t_idx
  ON player_positions (match_id, player_id, t_ms);

CREATE INDEX IF NOT EXISTS player_positions_match_track_t_idx
  ON player_positions (match_id, track_id, t_ms);

-- Optional: precomputed heatmap bins for instant UI rendering
CREATE TABLE IF NOT EXISTS heatmap_bins (
  match_id TEXT REFERENCES matches(match_id) ON DELETE CASCADE,
  player_id BIGINT REFERENCES players(player_id),
  grid_x INT,
  grid_y INT,
  count BIGINT,
  PRIMARY KEY (match_id, player_id, grid_x, grid_y)
);

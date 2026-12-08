# src/config.py
from __future__ import annotations
import os

def env(key: str, default: str):
    return os.getenv(key, default)

def env_bool(key: str, default: bool):
    return os.getenv(key, "1" if default else "0") in ["1", "true", "True", "yes", "YES"]

# -------------------------
# Core Path Resolvers
# -------------------------
def repo_root() -> str:
    return os.getenv("REPO_ROOT", "/workspace/football_vision")

def data_root() -> str:
    return os.getenv("DATA_ROOT", os.path.join(repo_root(), "data"))

def sportsalgo_data_root() -> str:
    default_root = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data",
        "sportsalgo_local",
    )
    return os.getenv("SPORTSALGO_DATA_ROOT", default_root)

def match_id() -> str:
    return os.getenv("MATCH_ID", "match_004")

def exp_id() -> str:
    return os.getenv("EXP_ID", "exp_01")

def dynamic_video_path() -> str:
    return os.getenv(
        "VIDEO_PATH",
        os.path.join(data_root(), "raw", match_id(), "input.mp4"),
    )

def players_parquet() -> str:
    return os.getenv(
        "PLAYERS_PARQUET_PATH",
        os.getenv(
            "PLAYERS_PARQUET",
            os.path.join(data_root(), "experiments", exp_id(), f"players_{match_id()}.parquet"),
        ),
    )

def player_keypoints_path() -> str:
    return os.getenv(
        "PLAYER_KEYPOINTS_PATH",
        os.path.join(data_root(), "experiments", exp_id(), f"player_keypoints_{match_id()}.parquet"),
    )

def output_parquet() -> str:
    return os.getenv(
        "TRACK_FACE_EMBEDDINGS_PATH",
        os.path.join(data_root(), "experiments", exp_id(), f"track_face_embeddings_{match_id()}.parquet"),
    )

# -------------------------
# Core video + player detect
# -------------------------
VIDEO_PATH = dynamic_video_path() # Unified from dynamic resolver

# -------------------------
# Detector configuration
# -------------------------
DETECTOR_BACKEND = env("DETECTOR_BACKEND", "yolo26")
PLAYER_MODEL_PATH = env("PLAYER_MODEL_PATH", "models/yolo26l.pt")  # non-pose; switch to yolo26l-pose.pt if keypoints needed
# TODO(B7): optimal batch size awaits the X2 pod run (conf-0.2 re-run piggyback); sentinel=4 lets the
# auto-VRAM logic decide (see VRAM_CAP_GB / VRAM_SAFETY_MARGIN_GB). Do NOT guess a hard value until X2 measures.
DETECT_BATCH_SIZE = int(env("DETECT_BATCH_SIZE", "4"))
DETECT_PREFETCH_QSIZE = int(env("DETECT_PREFETCH_QSIZE", "8"))
PLAYER_CONF = float(env("PLAYER_CONF", "0.35"))
PLAYER_IOU = float(env("PLAYER_IOU", "0.5"))
IMG_SIZE = int(env("IMG_SIZE", "1920"))  # raised to match 1080p video resolution for better far-field detection

SHOW_WINDOW = env_bool("SHOW_WINDOW", False)
WINDOW_NAME = env("WINDOW_NAME", "Player Detection")

SAVE_DEBUG_FRAMES = env_bool("SAVE_DEBUG_FRAMES", True)
DEBUG_DIR = env("DEBUG_DIR", "data/processed/debug_players")
DEBUG_SAVE_EVERY_N_FRAMES = int(env("DEBUG_SAVE_EVERY_N_FRAMES", "50"))

# -------------------------
# Tracking
# -------------------------
# LEGACY: read ONLY by the standalone src/tracking/track.py (Ultralytics ByteTrack path).
# The 9-stage exp_det_track pipeline (BoostTrack++) does NOT read this key. (B6)
TRACKER_CONFIG = env("TRACKER_CONFIG", "bytetrack.yaml")
PLAYER_KEYPOINTS_PATH = player_keypoints_path() # Unified

SAVE_TRACK_DEBUG_FRAMES = env_bool("SAVE_TRACK_DEBUG_FRAMES", True)
TRACK_DEBUG_DIR = env("TRACK_DEBUG_DIR", "data/processed/debug_tracks")
TRACK_DEBUG_SAVE_EVERY_N_FRAMES = int(env("TRACK_DEBUG_SAVE_EVERY_N_FRAMES", "50"))

SAVE_TRACKS_JSONL = env_bool("SAVE_TRACKS_JSONL", True)
TRACKS_OUTPUT_PATH = env("TRACKS_OUTPUT_PATH", "data/processed/player_tracks.jsonl")

# -------------------------
# Export
# -------------------------
TRACKS_JSONL_PATH = env("TRACKS_JSONL_PATH", TRACKS_OUTPUT_PATH)
PLAYERS_PARQUET_PATH = players_parquet() # Unified
FRAMES_PARQUET_PATH = env("FRAMES_PARQUET_PATH", "data/processed/frames.parquet")
FPS_OVERRIDE = float(env("FPS_OVERRIDE", "0")) if env("FPS_OVERRIDE", "") else None

# -------------------------
# Ball detection & tracking
# -------------------------
BALL_MODEL_PATH = env("BALL_MODEL_PATH", "/workspace/football_vision/models/ball_best.pt")
BALL_CONF = float(env("BALL_CONF", "0.05"))
BALL_IOU = float(env("BALL_IOU", "0.5"))
BALL_CLASS_ID = int(env("BALL_CLASS_ID", "0")) if env("BALL_CLASS_ID", "") else None

SAVE_BALL_DEBUG_FRAMES = env_bool("SAVE_BALL_DEBUG_FRAMES", True)
BALL_DEBUG_DIR = env("BALL_DEBUG_DIR", "data/processed/debug_ball")
BALL_DEBUG_SAVE_EVERY_N_FRAMES = int(env("BALL_DEBUG_SAVE_EVERY_N_FRAMES", "25"))

SAVE_BALL_JSONL = env_bool("SAVE_BALL_JSONL", True)
BALL_JSONL_PATH = env("BALL_JSONL_PATH", "data/processed/ball_detections.jsonl")

BALL_SHOW_WINDOW = env_bool("BALL_SHOW_WINDOW", False)
BALL_WINDOW_NAME = env("BALL_WINDOW_NAME", "Ball Detection")

BALL_DETECTIONS_JSONL = env("BALL_DETECTIONS_JSONL", BALL_JSONL_PATH)
BALL_TRACK_PARQUET_PATH = env("BALL_TRACK_PARQUET_PATH", "data/processed/ball_track.parquet")
BALL_TRACK_DEBUG_DIR = env("BALL_TRACK_DEBUG_DIR", "data/processed/debug_ball_track")
BALL_TRACK_DEBUG_SAVE_EVERY_N_FRAMES = int(env("BALL_TRACK_DEBUG_SAVE_EVERY_N_FRAMES", "50"))

BALL_MIN_AREA = int(env("BALL_MIN_AREA", "5"))
BALL_MAX_AREA = int(env("BALL_MAX_AREA", "800"))
BALL_MAX_JUMP_PX = int(env("BALL_MAX_JUMP_PX", "220"))
BALL_MAX_GAP_FRAMES = int(env("BALL_MAX_GAP_FRAMES", "25"))
BALL_REACQUIRE_AFTER = int(env("BALL_REACQUIRE_AFTER", "15"))

# -------------------------
# Identity / Face mapping
# -------------------------
MATCH_ID = match_id() # Unified
PLAYERS_DB_PATH = env("PLAYERS_DB_PATH", "data/processed/players_db.parquet")
IDENTITY_OUTPUT_PATH = env("IDENTITY_OUTPUT_PATH", f"data/processed/identity_{MATCH_ID}.parquet")
MERGED_IDENTITY_OUTPUT_PATH = env("MERGED_IDENTITY_OUTPUT_PATH", f"data/processed/merged_identity_{MATCH_ID}.parquet")
TRACK_FACE_EMBEDDINGS_PATH = output_parquet() # Unified

IDENTITY_FRAME_STRIDE = int(env("IDENTITY_FRAME_STRIDE", "10"))
IDENTITY_MAX_SAMPLES_PER_TRACK = int(env("IDENTITY_MAX_SAMPLES_PER_TRACK", "15"))
IDENTITY_SIM_THRESH = float(env("IDENTITY_SIM_THRESH", "0.6"))

# -------------------------
# Face Extraction
# -------------------------
TOP_K_FRAMES_PER_TRACK = int(env("TOP_K_FRAMES_PER_TRACK", "30"))
MAX_EMB_PER_TRACK = int(env("MAX_EMB_PER_TRACK", "20"))
MIN_BBOX_H = int(env("MIN_BBOX_H", "80"))
FACE_CANDIDATE_TEMPORAL_BINS = int(env("FACE_CANDIDATE_TEMPORAL_BINS", "5"))

STITCHING_PATH = env("MERGED_TRACKS_PATH", "")
FACE_FRAME_QUALITY_PATH = env("FACE_FRAME_QUALITY_PATH", "")
FACE_TOP_N_BY_QUALITY = int(env("FACE_TOP_N_BY_QUALITY", "0"))

FACE_CTX_ID = int(env("FACE_CTX_ID", "0"))
FACE_MODEL = env("FACE_MODEL", "insightface")
FACE_DET_SIZE = int(env("FACE_DET_SIZE", "640"))
FACE_MIN_DET_SCORE = float(env("FACE_MIN_DET_SCORE", "0.55"))
FACE_MIN_FACE_SIZE = int(env("FACE_MIN_FACE_SIZE", "30"))
FACE_MIN_BLUR_SCORE = float(env("FACE_MIN_BLUR_SCORE", "50.0"))
FACE_MAX_YAW = float(env("FACE_MAX_YAW", "35.0"))
FACE_MAX_PITCH = float(env("FACE_MAX_PITCH", "30.0"))
FACE_CROP_AREA_RATIO_MAX = float(env("FACE_CROP_AREA_RATIO_MAX", "0.65"))

FACE_MIN_FACE_SIZE_LOOSE = int(env("FACE_MIN_FACE_SIZE_LOOSE", "18"))
FACE_BLUR_LOOSE = float(env("FACE_BLUR_LOOSE", "25.0"))
FACE_DET_SCORE_LOOSE = float(env("FACE_DET_SCORE_LOOSE", "0.45"))
FACE_YAW_LOOSE = float(env("FACE_YAW_LOOSE", "50.0"))
FACE_PITCH_LOOSE = float(env("FACE_PITCH_LOOSE", "40.0"))
MAX_LOOSE_PER_TRACK = int(env("MAX_LOOSE_PER_TRACK", "2"))

FACE_PREFETCH = env_bool("FACE_PREFETCH", True)
FACE_PREFETCH_QSIZE = int(env("FACE_PREFETCH_QSIZE", "6"))
FACE_SEEK_READ = env("FACE_SEEK_READ", "auto")
FACE_SEEK_DENSITY = float(env("FACE_SEEK_DENSITY", "0.20"))
FACE_UNIFIED_SESSION = env_bool("FACE_UNIFIED_SESSION", True)
FACE_EMBED_BATCH = env_bool("FACE_EMBED_BATCH", False)
FACE_BENCHMARK = env_bool("FACE_BENCHMARK", False)
FACE_BENCHMARK_FRAMES = int(env("FACE_BENCHMARK_FRAMES", "0"))

ADAFACE_CKPT_PATH = env("ADAFACE_CKPT_PATH", "")
ADAFACE_ARCH = env("ADAFACE_ARCH", "ir_50")
ADAFACE_DIR = env("ADAFACE_DIR", "/workspace/adaface")

# -------------------------
# Experimental Det+Track Pipeline (exp_det_track/)
# These params are ONLY read by src/exp_det_track/ — no effect on production paths.
# -------------------------

# --- Experiment identity ---
PIPELINE_EXP_ID = env("PIPELINE_EXP_ID", "exp_03")

# --- VRAM management ---
VRAM_CAP_GB = float(env("VRAM_CAP_GB", "40"))           # Hard ceiling (GB); RTX 6000 Ada = 48GB physical
VRAM_SAFETY_MARGIN_GB = float(env("VRAM_SAFETY_MARGIN_GB", "8"))  # Subtracted before batch calc

# --- Post-detection NMS ---
NMS_IOU_THRESH = float(env("NMS_IOU_THRESH", "0.5"))    # Per-frame NMS IoU threshold (stage_2)
NMS_CONF_THRESH = float(env("NMS_CONF_THRESH", "0.35")) # Minimum confidence after NMS

# --- Tracker (Deep-EIoU / BoostTrack++) ---
TRACKER_BACKEND = env("TRACKER_BACKEND", "deep_eiou")      # "deep_eiou" (default) | "boosttrack"
CONCURRENT_TRACKER_PASSES = env_bool("CONCURRENT_TRACKER_PASSES", True)  # Forward+backward as OS processes
# §6 VALIDATED (session 33, pod run 2026-07-14): frags/player=4.071  HARM=0
# See: docs/data/changes/2026-07-14_session33_s6_h4_gpu_validation.md
TRACKER_MAX_AGE = int(env("TRACKER_MAX_AGE", "20"))      # §6: Reduced 60→20; 95.5% of re-acq ≤12f; connector (§4b) covers the tail
TRACKER_MIN_HITS = int(env("TRACKER_MIN_HITS", "3"))     # Min detections to confirm a track
TRACKER_IOU_THRESH = float(env("TRACKER_IOU_THRESH", "0.3"))  # IoU threshold for tracker matching

# --- Deep-EIoU fine thresholds (preserving prior stage_3/stage_4 defaults) ---
DEEP_EIOU_TRACK_THRESH = float(env("DEEP_EIOU_TRACK_THRESH", "0.60"))
DEEP_EIOU_LOW_THRESH = float(env("DEEP_EIOU_LOW_THRESH", "0.10"))
DEEP_EIOU_SCALES = env("DEEP_EIOU_SCALES", "1.0,1.1,1.2,1.3")
DEEP_EIOU_TENTATIVE_MAX_MISSES = int(env("DEEP_EIOU_TENTATIVE_MAX_MISSES", "0"))

# --- ORB Global Motion Compensation (accounts for camera panning) ---
ORB_GMC_ENABLED = env_bool("ORB_GMC_ENABLED", True)
ORB_GMC_DOWNSCALE = float(env("ORB_GMC_DOWNSCALE", "4.0"))  # Downscale factor for GMC speed; raised 2.0→4.0 for ~3x speedup (270px vs 540px ORB search)

# --- Chunk-parallel tracker (Stages 3+4) ---
# Set to 1 to disable chunking (runs single forward+backward pass — current behaviour).
# Set to N (e.g. 8) to split the video into N chunks and run N*2 tracker processes concurrently.
# Rule of thumb: n_chunks = min(n_cpu_cores // 2, 8). Do not exceed 16.
# On Linux (RunPod fork): negligible startup overhead, ~5-6x speedup on 8-core pod.
# On Windows (spawn): ~5s startup per process — leave at 1 on dev machine.
TRACKER_N_CHUNKS = int(env("TRACKER_N_CHUNKS", "1"))

# --- H4: OC-SORT Observation-centric Re-Update (ORU) ---
# Reference: Cao et al., CVPR 2023, "Observation-Centric SORT".
# When a track is re-associated after coasting G ≥ TRACKER_ORU_MIN_GAP frames, ORU retroactively
# corrects the Kalman state: restore to last-seen state → re-observe last position → predict forward
# G frames (with ROCM decay) → update with new detection. Gives a velocity estimated from TWO
# observed endpoints instead of pure Kalman extrapolation, tightening the predicted box at re-acq.
# Motivation: 92.4% of Stage-3 re-acquisitions happen within 10 frames — exactly the regime ORU
# helps (ROCM decay over short gaps still leaves non-trivial velocity error). Pairs with §6: shorter
# max_age kills ghosts fast, ORU improves accuracy of the remaining re-acquisitions.
# Flipped ON by default after successful GPU validation (session 33). See:
# docs/data/changes/2026-07-14_session33_H4_ORU_design.md
TRACKER_ORU_ENABLED = env_bool("TRACKER_ORU_ENABLED", True)  # H4 master gate; OFF = byte-identical
TRACKER_ORU_MIN_GAP = int(env("TRACKER_ORU_MIN_GAP", "2"))   # Minimum coast gap (frames) before ORU fires; 1-frame misses don't benefit

# --- §9.4 BIRTH GATE (sliver suppression at track spawn; default-OFF => byte-identical) ---
# ~35 of 36 sliver tracks are ghost/edge/low-conf detections that spawn a doomed new track (sliver_demo.py).
# When BIRTH_GATE_ENABLED, an UNMATCHED detection only spawns a new track if it clears ALL active sub-gates:
#   conf >= BIRTH_MIN_CONF, box height >= BIRTH_MIN_H, and (frame dims known) box not within
#   BIRTH_EDGE_MARGIN px of a frame border. A sub-gate is INACTIVE when its value is 0. OFF (default) or
#   all-zero => spawn loop is byte-identical to the shipped tracker. COSMETIC: slivers are 2.5% of rows and
#   0 purity effect (frags/core only). Edge check needs frame dims (from the GMC frame); skipped if absent.
BIRTH_GATE_ENABLED  = env_bool("BIRTH_GATE_ENABLED", False)          # master gate (OFF = byte-identical)
BIRTH_MIN_CONF      = float(env("BIRTH_MIN_CONF", "0.0"))            # suppress birth if det.conf < this (0 = inactive)
BIRTH_MIN_H         = float(env("BIRTH_MIN_H", "0.0"))              # suppress birth if box height(px) < this (0 = inactive)
BIRTH_EDGE_MARGIN   = float(env("BIRTH_EDGE_MARGIN", "0.0"))        # suppress birth if box within this many px of a frame edge (0 = inactive)

# --- Combination 3: OC-SORT Online Tracking + Swin6 Offline Tracklet Re-Linking ---
OCSORT_ENABLED: bool       = env_bool("OCSORT_ENABLED", False)
OCSORT_DET_THRESH: float   = float(env("OCSORT_DET_THRESH", "0.6"))
OCSORT_MAX_AGE: int        = int(env("OCSORT_MAX_AGE", "30"))
OCSORT_MIN_HITS: int       = int(env("OCSORT_MIN_HITS", "3"))
OCSORT_IOU_THRESH: float   = float(env("OCSORT_IOU_THRESH", "0.3"))
OCSORT_DELTA_T: int        = int(env("OCSORT_DELTA_T", "3"))
OCSORT_INERTIA: float      = float(env("OCSORT_INERTIA", "0.2"))
OCSORT_USE_OCR: bool       = env_bool("OCSORT_USE_OCR", True)
OCSORT_OCR_IOU_THRESH: float = float(env("OCSORT_OCR_IOU_THRESH", "0.3"))
OCSORT_ORU_MIN_GAP: int    = int(env("OCSORT_ORU_MIN_GAP", "2"))

SWIN6_RELINK_ENABLED: bool       = env_bool("SWIN6_RELINK_ENABLED", False)
SWIN6_RELINK_MAX_GAP: int        = int(env("SWIN6_RELINK_MAX_GAP", "60"))
SWIN6_RELINK_MAX_SPEED: float    = float(env("SWIN6_RELINK_MAX_SPEED", "30.0"))
SWIN6_RELINK_SIM_THRESH: float   = float(env("SWIN6_RELINK_SIM_THRESH", "0.65"))
SWIN6_RELINK_MIN_APP_COUNT: int  = int(env("SWIN6_RELINK_MIN_APP_COUNT", "3"))
SWIN6_RELINK_W_APP: float        = float(env("SWIN6_RELINK_W_APP", "0.6"))
SWIN6_RELINK_W_SPATIAL: float    = float(env("SWIN6_RELINK_W_SPATIAL", "0.25"))
SWIN6_RELINK_W_TEMPORAL: float   = float(env("SWIN6_RELINK_W_TEMPORAL", "0.15"))

# --- Combination 13: Quality-Gated Part-Aware Swin6 Re-ID (C13) ---
SWIN6_QUALITY_GATED_ENABLED: bool   = env_bool("SWIN6_QUALITY_GATED_ENABLED", False)
SWIN6_QUALITY_MIN_THRESH: float     = float(env("SWIN6_QUALITY_MIN_THRESH", "0.0"))
SWIN6_QUALITY_FLOOR: float          = float(env("SWIN6_QUALITY_FLOOR", "0.0"))
SWIN6_QUALITY_W_PART: float         = float(env("SWIN6_QUALITY_W_PART", "0.50"))
SWIN6_QUALITY_W_SCALE: float        = float(env("SWIN6_QUALITY_W_SCALE", "0.20"))
SWIN6_QUALITY_W_CONF: float         = float(env("SWIN6_QUALITY_W_CONF", "0.15"))
SWIN6_QUALITY_W_VOL: float          = float(env("SWIN6_QUALITY_W_VOL", "0.15"))
SWIN6_QUALITY_H_MIN_THRESH: float   = float(env("SWIN6_QUALITY_H_MIN_THRESH", "96.0"))
SWIN6_QUALITY_H_TARGET: float       = float(env("SWIN6_QUALITY_H_TARGET", "180.0"))
SWIN6_QUALITY_VOL_SAT: int          = int(env("SWIN6_QUALITY_VOL_SAT", "20"))


def validate_swin6_quality_config(
    enabled: bool = SWIN6_QUALITY_GATED_ENABLED,
    min_thresh: float = SWIN6_QUALITY_MIN_THRESH,
    floor: float = SWIN6_QUALITY_FLOOR,
    w_part: float = SWIN6_QUALITY_W_PART,
    w_scale: float = SWIN6_QUALITY_W_SCALE,
    w_conf: float = SWIN6_QUALITY_W_CONF,
    w_vol: float = SWIN6_QUALITY_W_VOL,
    h_min_thresh: float = SWIN6_QUALITY_H_MIN_THRESH,
    h_target: float = SWIN6_QUALITY_H_TARGET,
    vol_sat: int = SWIN6_QUALITY_VOL_SAT,
) -> None:
    """Validate C13 Quality-Gated Swin6 Re-ID configuration parameters."""
    if not isinstance(enabled, bool):
        raise TypeError(f"SWIN6_QUALITY_GATED_ENABLED must be bool, got {type(enabled).__name__}")
    if not isinstance(min_thresh, (int, float)) or not (0.0 <= min_thresh <= 1.0):
        raise ValueError(f"SWIN6_QUALITY_MIN_THRESH must be float in [0, 1], got {min_thresh}")
    if not isinstance(floor, (int, float)) or not (0.0 <= floor <= 1.0):
        raise ValueError(f"SWIN6_QUALITY_FLOOR must be float in [0, 1], got {floor}")
    for name, val in [("w_part", w_part), ("w_scale", w_scale), ("w_conf", w_conf), ("w_vol", w_vol)]:
        if not isinstance(val, (int, float)) or val < 0.0:
            raise ValueError(f"Weight {name} must be non-negative float, got {val}")
    if h_target <= h_min_thresh:
        raise ValueError(f"SWIN6_QUALITY_H_TARGET ({h_target}) must exceed H_MIN_THRESH ({h_min_thresh})")
    if not isinstance(vol_sat, int) or isinstance(vol_sat, bool) or vol_sat < 1:
        raise ValueError(f"SWIN6_QUALITY_VOL_SAT must be positive int, got {vol_sat}")



def validate_ocsort_config(
    enabled: bool = OCSORT_ENABLED,
    det_thresh: float = OCSORT_DET_THRESH,
    max_age: int = OCSORT_MAX_AGE,
    min_hits: int = OCSORT_MIN_HITS,
    iou_thresh: float = OCSORT_IOU_THRESH,
    delta_t: int = OCSORT_DELTA_T,
    inertia: float = OCSORT_INERTIA,
    ocr_iou_thresh: float = OCSORT_OCR_IOU_THRESH,
    oru_min_gap: int = OCSORT_ORU_MIN_GAP,
) -> None:
    """Validate OC-SORT configuration parameters and ranges."""
    if not isinstance(enabled, bool):
        raise TypeError(f"OCSORT_ENABLED must be bool, got {type(enabled).__name__}")
    if not isinstance(det_thresh, (int, float)):
        raise TypeError(f"OCSORT_DET_THRESH must be numeric, got {type(det_thresh).__name__}")
    if not isinstance(max_age, int) or isinstance(max_age, bool):
        raise TypeError(f"OCSORT_MAX_AGE must be int, got {type(max_age).__name__}")
    if not isinstance(min_hits, int) or isinstance(min_hits, bool):
        raise TypeError(f"OCSORT_MIN_HITS must be int, got {type(min_hits).__name__}")
    if not isinstance(iou_thresh, (int, float)):
        raise TypeError(f"OCSORT_IOU_THRESH must be numeric, got {type(iou_thresh).__name__}")
    if not isinstance(delta_t, int) or isinstance(delta_t, bool):
        raise TypeError(f"OCSORT_DELTA_T must be int, got {type(delta_t).__name__}")
    if not isinstance(inertia, (int, float)):
        raise TypeError(f"OCSORT_INERTIA must be numeric, got {type(inertia).__name__}")
    if not isinstance(ocr_iou_thresh, (int, float)):
        raise TypeError(f"OCSORT_OCR_IOU_THRESH must be numeric, got {type(ocr_iou_thresh).__name__}")
    if not isinstance(oru_min_gap, int) or isinstance(oru_min_gap, bool):
        raise TypeError(f"OCSORT_ORU_MIN_GAP must be int, got {type(oru_min_gap).__name__}")

    if not (0.0 < det_thresh <= 1.0):
        raise ValueError(f"OCSORT_DET_THRESH must be in (0.0, 1.0], got {det_thresh}")
    if max_age <= 0:
        raise ValueError(f"OCSORT_MAX_AGE must be > 0, got {max_age}")
    if min_hits <= 0:
        raise ValueError(f"OCSORT_MIN_HITS must be > 0, got {min_hits}")
    if not (0.0 < iou_thresh <= 1.0):
        raise ValueError(f"OCSORT_IOU_THRESH must be in (0.0, 1.0], got {iou_thresh}")
    if delta_t <= 0:
        raise ValueError(f"OCSORT_DELTA_T must be > 0, got {delta_t}")
    if not (0.0 <= inertia <= 1.0):
        raise ValueError(f"OCSORT_INERTIA must be in [0.0, 1.0], got {inertia}")
    if not (0.0 < ocr_iou_thresh <= 1.0):
        raise ValueError(f"OCSORT_OCR_IOU_THRESH must be in (0.0, 1.0], got {ocr_iou_thresh}")
    if oru_min_gap < 1:
        raise ValueError(f"OCSORT_ORU_MIN_GAP must be >= 1, got {oru_min_gap}")


def validate_swin6_relink_config(
    enabled: bool = SWIN6_RELINK_ENABLED,
    max_gap: int = SWIN6_RELINK_MAX_GAP,
    max_speed: float = SWIN6_RELINK_MAX_SPEED,
    sim_thresh: float = SWIN6_RELINK_SIM_THRESH,
    min_app_count: int = SWIN6_RELINK_MIN_APP_COUNT,
    w_app: float = SWIN6_RELINK_W_APP,
    w_spatial: float = SWIN6_RELINK_W_SPATIAL,
    w_temporal: float = SWIN6_RELINK_W_TEMPORAL,
) -> None:
    """Validate Swin6 offline tracklet re-linking configuration parameters."""
    if not isinstance(enabled, bool):
        raise TypeError(f"SWIN6_RELINK_ENABLED must be bool, got {type(enabled).__name__}")
    if not isinstance(max_gap, int) or isinstance(max_gap, bool):
        raise TypeError(f"SWIN6_RELINK_MAX_GAP must be int, got {type(max_gap).__name__}")
    if not isinstance(max_speed, (int, float)):
        raise TypeError(f"SWIN6_RELINK_MAX_SPEED must be numeric, got {type(max_speed).__name__}")
    if not isinstance(sim_thresh, (int, float)):
        raise TypeError(f"SWIN6_RELINK_SIM_THRESH must be numeric, got {type(sim_thresh).__name__}")
    if not isinstance(min_app_count, int) or isinstance(min_app_count, bool):
        raise TypeError(f"SWIN6_RELINK_MIN_APP_COUNT must be int, got {type(min_app_count).__name__}")
    if not isinstance(w_app, (int, float)):
        raise TypeError(f"SWIN6_RELINK_W_APP must be numeric, got {type(w_app).__name__}")
    if not isinstance(w_spatial, (int, float)):
        raise TypeError(f"SWIN6_RELINK_W_SPATIAL must be numeric, got {type(w_spatial).__name__}")
    if not isinstance(w_temporal, (int, float)):
        raise TypeError(f"SWIN6_RELINK_W_TEMPORAL must be numeric, got {type(w_temporal).__name__}")

    if max_gap <= 0:
        raise ValueError(f"SWIN6_RELINK_MAX_GAP must be > 0, got {max_gap}")
    if max_speed <= 0.0:
        raise ValueError(f"SWIN6_RELINK_MAX_SPEED must be > 0.0, got {max_speed}")
    if not (-1.0 <= sim_thresh <= 1.0):
        raise ValueError(f"SWIN6_RELINK_SIM_THRESH must be in [-1.0, 1.0], got {sim_thresh}")
    if min_app_count < 1:
        raise ValueError(f"SWIN6_RELINK_MIN_APP_COUNT must be >= 1, got {min_app_count}")
    if w_app < 0.0 or w_spatial < 0.0 or w_temporal < 0.0:
        raise ValueError("SWIN6_RELINK weights must be non-negative")
    if (w_app + w_spatial + w_temporal) <= 0.0:
        raise ValueError("Sum of SWIN6_RELINK weights must be > 0.0")


validate_ocsort_config()
validate_swin6_relink_config()

# --- Forward/backward track merge ---
MERGE_IOU_THRESH = float(env("MERGE_IOU_THRESH", "0.25"))  # Lowered 0.35→0.25: at 0.35, 6 borderline backward tracks became orphans; 0.25 catches more fwd-bwd pairs
MERGE_MIN_OVERLAP_RATIO = float(env("MERGE_MIN_OVERLAP_RATIO", "0.3"))  # Min co-existing frame fraction
# S1-FIX (session 28, FINDINGS §30.1): Stage-5 per-detection dedup pass. When True, a NEW pass AFTER
# merge+orphan enforces (frame_id, src_det_idx) -> <=1 output track, removing the 1,995 duplicate
# assignments (fwd×orphan 1:1-Hungarian orphaning + fwd×fwd pass ID-disagreement). C3 better-than-neutral.
# Flipped ON per session-30 DISPATCH_flip_appearance_ON.md (2026-07-11).
# See scripts/probe_bpbreid/s1_stage5_dup_audit.py.
STAGE5_DEDUP_ENABLED = env_bool("STAGE5_DEDUP_ENABLED", True)

# --- 1h: Stage-5 appearance VETO (2026-07-16 DISPATCH, targets the 7 wrong Stage-5 merges from I0-2) -----
# ROOT CAUSE (phase0 I0-2): of the 27/77 impure Stage-5 tracklets, 20 are Stage-3/4 mid-track swaps and
# **7 are Stage-5 merges** — the Hungarian paired a forward track with a backward track belonging to a
# DIFFERENT player, because mean-IoU over the co-existing window cannot tell two overlapping players apart.
# SHAPE — a VETO, never a proposer (respects "Stage-5 stays motion-only", the same spirit as the neg-graph):
# motion (the Hungarian + the MERGE_IOU_THRESH gate) PROPOSES a (fwd, bwd) pair; this is a POST-proposal
# check that can only BLOCK it. The cost matrix and the assignment are UNTOUCHED — appearance never re-ranks
# or re-pairs, so it cannot invent a merge geometry did not already propose. A vetoed pair simply does not
# merge: the forward track stays alone and the backward track becomes a 200001+ orphan, which the Stage-6
# connector / WS-merge multicut can still re-stitch on appearance evidence (a fragment, not a wrong ID).
# On ABSTAIN (no descriptor on either side) there is NO veto — motion decides (that class is Parts B+C).
# Uses the SHARED masked_cosine_with_unmasked_fallback (Part-A), so it never diverges from §4b / §3.
# Default-OFF => Stage-5 output BYTE-IDENTICAL (embeddings are not even loaded). Measured in Phase 2.
STAGE5_APP_VETO_ENABLED = env_bool("STAGE5_APP_VETO_ENABLED", False)
# ⚠️ UNMEASURED PLACEHOLDER — NOT derived, and deliberately NOT REID_APP_SIM_FLOOR (0.9098). Like the §3
# floor this is a confident-mismatch BREAK, a different task/distribution from the cross-tracklet re-acq
# ACCEPT: it must fire ONLY when the two sides are confidently DIFFERENT players, because a false veto costs
# a fragment. Seeded at the §3 break floor (0.75) purely as a starting point. DERIVE it in Phase 2 by sweep
# ({0.70,0.75,0.80}) picking the value that breaks the most of the 7 wrong merges at ZERO good-merge breaks,
# and re-measure frags/HARM — do NOT credit this lever with anything until that sweep runs. §3 is the
# cautionary precedent: a break-veto that looks principled can still be net-negative by over-fragmenting.
STAGE5_APP_VETO_FLOOR = float(env("STAGE5_APP_VETO_FLOOR", "0.75"))

# --- AFLink offline tracklet stitching ---
AFLINK_ENABLED = env_bool("AFLINK_ENABLED", True)
# AFLINK_MAX_GAP_FRAMES intentionally EXCEEDS TRACKER_MAX_AGE (60 > 20). The connector must cover
# the tail events max_age now kills early (the 11–15f re-acq band + the longer re-entries the
# tracker cannot hold). The old 30f was "match max_age"; now connector is the primary tail catcher.
AFLINK_MAX_GAP_FRAMES = int(env("AFLINK_MAX_GAP_FRAMES", "60"))  # Intentionally > TRACKER_MAX_AGE=20; connector covers the tail (§4b appearance arm ON)
AFLINK_MAX_DIST_PX = int(env("AFLINK_MAX_DIST_PX", "100"))
AFLINK_SCORE_THRESH = float(env("AFLINK_SCORE_THRESH", "0.5"))

# --- Backfill ---
BACKFILL_INTERP_ENABLED = env_bool("BACKFILL_INTERP_ENABLED", True)
BACKFILL_KALMAN_ENABLED = env_bool("BACKFILL_KALMAN_ENABLED", True)
BACKFILL_OPTFLOW_ENABLED = env_bool("BACKFILL_OPTFLOW_ENABLED", False)    # opt-in
BACKFILL_MAX_GAP_FRAMES = int(env("BACKFILL_MAX_GAP_FRAMES", "60"))
# REMOVED 2026-07-16 (session 33, owner-confirmed): the Stage-7c YOLO redetect backfill and its keys
# (BACKFILL_REDETECT_ENABLED / REDETECT_CROP_PAD_PX / REDETECT_CONF_THRESH). The detector is good enough,
# so the sub-method was dropped rather than kept dormant. It was already dead (default-OFF and never
# enabled on the orchestrated path), so removal is behavior-preserving. interp/kalman backfill are ON
# and load-bearing — untouched.

# --- Smoothing ---
# GSI-ONLY (B5): only "gsi" is implemented. "rts"/"spline" are forward-compat stubs that raise
# NotImplementedError in stage_8_smooth.run_smooth() — the loud raise is intentional; keep it.
SMOOTHING_METHOD = env("SMOOTHING_METHOD", "gsi")  # "gsi" (implemented) | "rts"/"spline" (stub → raises)
GSI_TAU = int(env("GSI_TAU", "10"))                # Gaussian kernel width for GSI

# --- Pipeline orchestration ---
# Override checkpoint dir (default: data/experiments/{PIPELINE_EXP_ID}/pipeline/)
PIPELINE_CHECKPOINT_DIR = env("PIPELINE_CHECKPOINT_DIR", "")
PIPELINE_FORCE_RERUN = env_bool("PIPELINE_FORCE_RERUN", False)  # Delete checkpoints, re-run all stages

# --- ReID Embedding (Stage 2b) ---
# REID_EMBED_ENABLED=True — swin6 (#8) is SHIPS-ELIGIBLE (ship-gate LOCKED 2026-07-11T16:11Z).
# Flipped ON per session-30 DISPATCH_flip_appearance_ON.md (2026-07-11).
# REID_EMBED_DIM / REID_NUM_PARTS = 0 means "read from model"; set after first probe run.
REID_EMBED_ENABLED      = env_bool("REID_EMBED_ENABLED", True)
# Default flipped prtreid -> bpbreid_swin6_from_test2 on 2026-07-16 (session 33) to complete the 1a reconcile:
# the validated 4.071 stack is a SWIN6 stack (REID_APP_SIM_FLOOR=0.9098 and MULTICUT_FLOOR=0.95 are both
# swin6-derived), but the producer still defaulted to prtreid — so a from-scratch no-override run embedded
# with prtreid and fed swin6-derived floors, which does NOT reproduce 4.071. The consumer reads whatever
# Stage-2b PRODUCED, so the producer is the key that has to move.
# ⚠️ CROSS-SPLIT: score a clip ONLY with the model that did NOT train on it — test1 clip <- from_test2 (this
# default), test2 clip <- from_test1. This default is correct for the test_1 clip that produced 4.071 and is
# WRONG for a test_2 clip; override REID_BACKEND=bpbreid_swin6_from_test1 there. LG1: swin6 is license-clean
# (timm-MIT + in-domain football, Part C.4) — the occ-duke CC-BY-NC warning does not fire for this default.
REID_BACKEND            = env("REID_BACKEND", "bpbreid_swin6_from_test2")  # swin6 cross-split arm (test1 clip); see CROSS-SPLIT note above
REID_MODEL_PATH         = env("REID_MODEL_PATH", "models/reid/prtreid-soccernet-baseline.pth.tar")
REID_HRNET_PATH         = env("REID_HRNET_PATH", "models/reid/hrnetv2_w32_imagenet_pretrained.pth")
# §13 BPBReID probe arms (additive; default backend stays prtreid). num_parts/embed_dim are READ
# from each checkpoint's embedded yacs config at load — never hardcoded here.
REID_BPBREID_DUKE5_PATH    = env("REID_BPBREID_DUKE5_PATH",    "models/reid/bpbreid_dukemtmcreid_hrnet32_10669.pth")
REID_BPBREID_OCCDUKE8_PATH = env("REID_BPBREID_OCCDUKE8_PATH", "models/reid/bpbreid_occluded_duke_hrnet32.pth")
# §9 in-domain Swin-B 6-part arms (the #8 ship-gate producer). Two CROSS-SPLIT directions — score a
# clip ONLY with the model that did NOT train on it: test1 clip <- from_test2, test2 clip <- from_test1.
# Swin-B backbone (timm), K/D read from each checkpoint's embedded config (6/512). NO HRNet backbone.
# Default backend stays prtreid; these are inert until REID_BACKEND selects them. LG1: license-clean
# candidate (ImageNet/timm swin + in-domain football, no occ-duke init) — verified in Part C.4.
REID_BPBREID_SWIN6_FROM_TEST1_PATH = env("REID_BPBREID_SWIN6_FROM_TEST1_PATH", "models/reid/swin6_from_test1_542081001.pth.tar")
REID_BPBREID_SWIN6_FROM_TEST2_PATH = env("REID_BPBREID_SWIN6_FROM_TEST2_PATH", "models/reid/swin6_from_test2_390549449.pth.tar")
REID_BPBREID_SWIN6_CANDIDATE_PATH = env("REID_BPBREID_SWIN6_CANDIDATE_PATH", "models/reid/swin6_from_test2_220294995.pth.tar")
REID_BPBREID_SWIN6_CANDIDATE_SIZE = int(env("REID_BPBREID_SWIN6_CANDIDATE_SIZE", "1064198809"))
REID_BPBREID_SWIN6_CANDIDATE_SHA256 = env("REID_BPBREID_SWIN6_CANDIDATE_SHA256", "ed8820feda35323a45b06dc905d210e1a6e048075b0206217d987465633902b0")
REID_BPBREID_SWIN6_CANDIDATE_SHA256_HEAD = env("REID_BPBREID_SWIN6_CANDIDATE_SHA256_HEAD", "ed8820feda35323a")
REID_INPUT_H            = int(env("REID_INPUT_H", "384"))
REID_INPUT_W            = int(env("REID_INPUT_W", "128"))
# --- C1 aspect arm (2026-07-16 DISPATCH, 1d) — crop resize geometry -------------------------------
# The shipped path STRETCHES the tight bbox crop to REID_INPUT_H x REID_INPUT_W (the torchreid test
# transform: no padding, distort to target). A player bbox is rarely 3:1, so the stretch anisotropically
# distorts body proportions — and the distortion FACTOR varies with the bbox aspect, so the SAME player
# at two different box shapes lands at two different points in embedding space. That is a candidate source
# of cross-tracklet cosine noise, hence the arm.
# When True: scale the crop by min(H/ch, W/cw) (aspect PRESERVED), then centre-pad to the target. Padding
# is applied in the NORMALIZED domain with 0.0 == the ImageNet mean colour, so the pad is neutral to the
# backbone rather than a black border the conv stack reads as content.
# Default False => STRETCH => BYTE-IDENTICAL to the pre-1d path (the aspect branch is never taken).
# Ablated in Phase 2 vs stretch (rides the Parts-B re-embed). Applies to BOTH Stage-2b and Stage-5b, which
# share _preprocess_crop — so producer and sampled-producer stay geometrically consistent.
REID_RESIZE_ASPECT_PRESERVE = env_bool("REID_RESIZE_ASPECT_PRESERVE", False)
REID_EMBED_DIM          = int(env("REID_EMBED_DIM", "0"))         # 0 = read from model on first run
REID_NUM_PARTS          = int(env("REID_NUM_PARTS", "0"))         # 0 = read from model on first run
REID_BATCH_SIZE         = int(env("REID_BATCH_SIZE", "32"))
REID_MIN_BBOX_H         = int(env("REID_MIN_BBOX_H", "96"))
# --- 1c / Parts C: CONTEXT MARGIN on the embed crop (ported from ws_crops.PAD, 2026-07-16) --------------
# The shipped producer cuts the TIGHT detector box, so a slightly-tight box amputates head/feet and the
# descriptor is built from a partial body. ws_crops (the owner-facing visual engine, whose crops the owner
# accepted as judgeable) cuts every crop with a 10% context margin for exactly this reason — this ports that
# same margin to the PRODUCTION crop so the embedded pixels match the crops identity was judged on.
# Expressed as a FRACTION of each box dimension, expanded on all four sides then clamped to the frame
# (the clamp is why this cannot push a box out of bounds). Applied AFTER the REID_MIN_BBOX_H gate, so the
# margin can never sneak a below-height detection past the gate — the gate still reads the RAW box height.
# This is the "context-margin half of C1" and is shared by Stage-2b and Stage-5b via the same cut.
# Default 0.0 => TIGHT box => BYTE-IDENTICAL to the pre-1c path. ws_crops' own value is 0.10.
REID_CROP_CONTEXT_MARGIN = float(env("REID_CROP_CONTEXT_MARGIN", "0.0"))
REID_USE_FP16           = env_bool("REID_USE_FP16", True)
REID_APP_MIN_TRACK_AGE  = int(env("REID_APP_MIN_TRACK_AGE", "10"))  # maturity gate (§3/§4 consumer)

# --- G2 / Stage-5b tracklet-sampled embedding producer (R4; master-plan §3) ---
# Selects which appearance-embedding PRODUCER feeds the Stage-6 appearance consumers:
#   REID_EMBED_MODE="all"     (DEFAULT) -> Stage 2b embeds EVERY NMS-kept detection; the consumer reads
#                                          stage_2b_embeddings.parquet. Pipeline is BYTE-IDENTICAL to a
#                                          pre-G2 build (G2 is inert; this is the C1 discipline).
#   REID_EMBED_MODE="sampled"           -> Stage 5b embeds only K quality-gated crops PER MERGED TRACKLET
#                                          (both endpoints + evenly spaced); the consumer reads
#                                          stage_5b_embeddings.parquet. ~10-50x fewer model forwards.
# Stage 5b runs AFTER Stage 5 (needs track_id) and embeds with the SAME REID_BACKEND as Stage 2b (the
# swin6 arm when appearance runs — K/D read from the checkpoint). The winning per-track aggregate is the
# EXISTING aggregate_track_parts mean-of-means (X3 settled the metric — top-K pairing REGRESSES; volume
# averaging is the signal, so G2's ~10 sampled crops must retain enough volume: its <=2-pt score_labels
# acceptance vs the full-2b swin6 number is the real test). Consumers "read whichever exists" via this mode.
REID_EMBED_MODE         = env("REID_EMBED_MODE", "all")            # "all" (2b, default) | "sampled" (5b)
REID_SAMPLE_K           = int(env("REID_SAMPLE_K", "10"))          # crops embedded per merged tracklet (Stage 5b)
# Right-moment over-sampling (session-30 Change 1). 1.0 (DEFAULT) = BYTE-IDENTICAL to the pre-oversample
# path (sample K, drop flagged). >1.0 = over-sample M=round(OVERSAMPLE*K) evenly-spaced positions, run the
# crop gate, then select K UNFLAGGED crops by greedy temporal spread, topping up with least-`badness`
# flagged ones to reach K. Restores the X3 volume floor the plain drop-flagged path erodes on bad-crop
# tracks WITHOUT collapsing to best-K badness ranking (X3 killed that). Owner-retunable; default-inert.
REID_SAMPLE_OVERSAMPLE  = float(env("REID_SAMPLE_OVERSAMPLE", "1.0"))  # M = round(this * REID_SAMPLE_K) candidates
# --- 1c / Parts C: ws_crops selection for the Stage-5b sampled producer (2026-07-16) --------------------
# Replaces select_right_moment's spread+badness reduction with the ws_crops rule: best ws_crop_score crop
# per temporal bucket, after a min-height sliver gate. WHY port it: ws_crops cut the crops the OWNER judged
# identity from and accepted as judgeable, so this makes the production descriptor use the SAME selection
# the owner validated. Ranking is WITHIN a bucket only, so temporal spread survives by construction — that
# is what keeps it compatible with X3 (global best-K ranking collapses accuracy 92%->66%; volume is the
# signal). Default-OFF => Stage-5b selection BYTE-IDENTICAL. Measured in Phase 2 (Parts-C production
# selection). NOTE: only affects REID_EMBED_MODE="sampled" (Stage-5b); the default "all" mode embeds every
# detection at Stage-2b and has no per-tracklet selection to make (no track_id at 2b — the 2b/6 seam).
REID_CROP_SELECT_WS     = env_bool("REID_CROP_SELECT_WS", False)
# Min box height for the ws sliver gate. ws_crops' own value is 90 (arm/sliver boxes below this are dropped
# before ranking). Owner-retunable; relaxed automatically if it would empty a track's candidate set.
REID_CROP_SELECT_MIN_H  = int(env("REID_CROP_SELECT_MIN_H", "90"))

# --- §4b appearance re-acq consumer (swin6: in-domain Swin-B 6-part, visibility-WEIGHTED masked cosine) ---
# session-29: the appearance model is now the in-domain, license-clean swin6 (#8). The consumer's
# cross-tracklet metric is masked_mean_cosine (vis-weighted) — Part C.2 measured vis-weighted BEAT
# vis-free on this in-domain vis head (91.7% vs 86.3%); the occ-duke "vis-free wins" result did NOT
# transfer. Wired into Stage-6 AFLink as a ranking tiebreaker among motion-plausible candidates + an
# absolute floor-gate (V1) and the arm-4b proposer (G1). Default-OFF => Stage-6 stays BYTE-IDENTICAL to
# motion-only. CASUAL domain only: appearance is at chance for same-jersey teammates (session-24), so
# the consumer force-disables when JERSEY_MODE=True.
JERSEY_MODE                = env_bool("JERSEY_MODE", False)   # True = same-kit teammates => appearance OFF
# Flipped ON per session-30 DISPATCH_flip_appearance_ON.md (2026-07-11). Ship-gate LOCKED.
REID_APP_CONSUMER_ENABLED  = env_bool("REID_APP_CONSUMER_ENABLED", True)   # gate the §4b AFLink consumer
# Appearance backend IDENTITY — used ONLY to resolve the LG1 license read at Stage-6 entry (the parquet
# does not record its producer). swin6 is timm-MIT + in-domain football (license-clean, Part C.4), so the
# occ-duke CC-BY-NC warning no longer fires. Both cross-split checkpoints share this license; the actual
# producer checkpoint is chosen per-run (cross-split at eval: test1<-from_test2). The consumer reads
# whatever Stage-2b PRODUCED (REID_BACKEND), so to run swin6 appearance the producer must be a swin6 arm.
REID_APP_EMBED_BACKEND     = env("REID_APP_EMBED_BACKEND", "bpbreid_swin6_from_test2")
# REID_APP_SIM_FLOOR is COMPUTED, NOT a magic literal: scripts/probe_bpbreid/derive_app_floor.py on
# owner_labels.json separates 72 true-match swin6 vis-weighted cosines from 26 NONE-case top cosines
# (ROC-AUC 0.9645). Youden-J threshold = 0.9098 (TPR 0.944, FPR 0.077; accuracy-max alt 0.8359).
# swin6 / vis-weighted (masked) / casual / n=73. RETIRES the occ-duke 0.9186 (vis-free arm-E, AUC 0.937).
# Re-derive when the next in-domain retrain lands. Report: docs/data/changes/2026-07-10_session29_swin6_wiring.md.
REID_APP_SIM_FLOOR         = float(env("REID_APP_SIM_FLOOR", "0.9098"))

# --- Lever 1 Part A: unmasked-cosine fallback on masked ABSTAIN (2026-07-12 DISPATCH_lever1_abstain) ---
# ROOT CAUSE (WS-research 1b): when masked_mean_cosine is NaN (0 jointly-visible parts) the §4b veto is
# INERT and pure geometry decides -> bad merges of nearby different players (e.g. (16,35): masked=NaN but
# UNMASKED cos=0.70 -> geometry merged). When enabled, on a masked-NaN abstain WITH descriptors on both
# sides, fall back to the UNMASKED cosine (mean_cosine over all 6 swin6 parts, visibility ignored) so the
# floor-gate veto can still FIRE. Computed from the EXISTING embeddings (no re-embed). Default-OFF =>
# byte-identical (the fallback branch is never taken). Floor is SEPARATE from the masked floor (different
# distribution) — measure {0.85, 0.90, 0.95}; 0.95 default. Does NOT help the NO-descriptor abstains
# (all-crops-dropped by REID_MIN_BBOX_H) — those are Parts B+C (pod re-embed).
# Default flipped False->True 2026-07-16 (session 33): REQUIRED for the validated 4.071 stack (Part-A ON).
# Was an env override; see the verdict §8 coherence flag. Flipped together with STAGE6_MULTICUT_ENABLED.
REID_APP_UNMASKED_FALLBACK = env_bool("REID_APP_UNMASKED_FALLBACK", True)
REID_APP_UNMASKED_FLOOR    = float(env("REID_APP_UNMASKED_FLOOR", "0.95"))

# --- Lever 2: geometric-merge appearance gating on TOTAL ABSTAIN (2026-07-14 DISPATCH_lever2_geomgate) ---
# ROOT CAUSE (WS-research 1b): on TOTAL appearance abstain (no descriptor on one/both sides — all crops
# below REID_MIN_BBOX_H=96), the §4b veto and Part-A unmasked fallback are both INERT (no descriptor to
# fall back to), so pure geometry (gap ≤ 60 + dist ≤ 100) merges nearby DIFFERENT players. Part A fixed
# the masked-NaN-with-descriptors class; this fixes the NO-descriptor class WITHOUT a re-embed.
# When AFLINK_GEOM_REQUIRE_APP=True AND the appearance system is ON (track_app is not None), any
# geometric stitch candidate where appearance TOTALLY ABSTAINS (no embedding on either side) is REFUSED.
# When False (default) OR appearance is OFF → byte-identical to the pre-Lever-2 path.
# Default True->False 2026-07-16 (session 33): Lever-2 is NOT part of the validated 4.071 stack and its net
# effect is UNMEASURED. Default-OFF keeps the reconciled defaults == the validated configuration; the net is
# measured in Phase 2 and this flips only if net-positive at HARM=0.
AFLINK_GEOM_REQUIRE_APP    = env_bool("AFLINK_GEOM_REQUIRE_APP", False)

# --- WS-merge: constrained-multicut merge layer (Stage-6 post-AFLink; 2026-07-12 DISPATCH_wsmerge_multicut) ---
# WS-research Component 3 = GO: constrained multicut-on-greedy beats greedy at co-present-HARM=0. On the
# Part-A-ON base (unmasked fallback un-merges the false merges first), a strictly-ADDITIVE GAEC pass then
# re-merges appearance-confirmed fragments greedy missed. Owner labelled the recoveries: the high-conf
# (cos >= 0.95) band is ALL genuine SAME; the 4 DIFF all live in the marginal 0.92-0.94 band, so the 0.95
# floor fences them out. Runs AFTER Stage-6 AFLink on the current partition + swin6 embeddings + neg-graph:
#   - attractive edge = masked_mean_cosine >= MULTICUT_FLOOR (with the Part-A unmasked fallback on abstain);
#   - repulsive = neg-graph co-present cannot-link (HARD constraint, 0 violations by construction);
#   - GAEC seeded on the current partition — ONLY merges clusters, never splits (strictly additive).
# Gap is NOT limited: the multicut recovers long re-entries by construction; the 0.95 floor + hard
# cannot-link are the safety, replacing the AFLink 60f ceiling for appearance-confirmed pairs. CASUAL only:
# JERSEY_MODE=True force-disables it (same-kit at chance, session-24). MULTICUT_FLOOR is DELIBERATELY 0.95
# (NOT the shipped 0.9098 §4b floor) — the marginal band is where the DIFF pairs live. Default-OFF =>
# Stage-6 output BYTE-IDENTICAL (the merge block is skipped).
# --- 1b: per-lever attribution logging (2026-07-16 DISPATCH_consolidation_attribution_bc §1b) ---
# WHY: every Phase-2 lever reports only a COUNT (n_app_vetoed, n_geom_refused, n_multicut_contracted...),
# and a count cannot be attributed — it says how many decisions a lever made, not what those decisions did
# to frags/HARM. The session-33 §3 debacle is the cost of that gap: a lever was credited with a 65→58 gain
# it did not produce (the veto was inert), and nobody could tell because no per-decision record existed.
# This dumps the DECISION EDGES + their counterfactuals so `attribute_levers.py` can replay the partition
# with one lever left out (post-hoc leave-one-out) and produce a real per-lever frags/HARM delta from ONE
# run — instead of N ablation runs, or (worse) an inferred attribution.
# Additive + observational: it only serialises stats that already exist. Default-OFF; when ON, the ONLY
# effect is one extra JSON side-file — the stage parquets are byte-identical either way (the C1 discipline).
LEVER_LOG_ENABLED          = env_bool("LEVER_LOG_ENABLED", False)   # master gate; ON = write the side-file
LEVER_LOG_FILENAME         = env("LEVER_LOG_FILENAME", "lever_attribution_log.json")  # written into the run's pipeline/ ckpt dir

STAGE6_MULTICUT_ENABLED    = env_bool("STAGE6_MULTICUT_ENABLED", True)   # master gate for the WS-merge pass
# Default flipped False->True 2026-07-16 (session 33): REQUIRED for the validated 4.071 stack. Previously the
# campaign number needed this as an env override, so shipped defaults != validated configuration (verdict §8
# coherence flag). Pairs with REID_APP_UNMASKED_FALLBACK=True — flipped together; 4.071 needs BOTH.
MULTICUT_FLOOR             = float(env("MULTICUT_FLOOR", "0.95"))         # attractive-edge cosine floor (fences the marginal band)

# --- §3 in-tracker appearance VETO (Stage-3/4 association guard; 2026-07-13 DISPATCH_s3_intrack) ---
# Occlusion audit (WS-research Component 2) = §3 GO: 65% (13/20) of mid-track swaps are occlusion/crossing-
# born — the motion-only tracker reassigns identity at box crossings where motion can't tell players apart.
# Appearance is a VETO ONLY (never a proposer): motion (BoostTrack++ cascade) proposes a (track, det) match;
# on a POST-cascade check, if the det's swin6 descriptor is confidently DIFFERENT from the track's running
# appearance the assignment is BLOCKED — the det spawns/continues its own track (a pure fragment WS-merge
# re-stitches downstream at 0.95), the track coasts per max_age. On abstain (no descriptor either side) NO
# veto (motion decides — that class is Parts B+C). Uses the Stage-2b per-detection embeddings (produced
# before tracking); the running appearance is the incremental visibility-weighted mean (identical math to
# aggregate_track_parts, maintained online — NOT a forked EMA). Engaged only after REID_APP_MIN_TRACK_AGE
# contributing descriptors (never veto off a 1-2-sample running appearance at the exact risky crossing).
# Default-OFF => stage_3/stage_4 BYTE-IDENTICAL (embeddings not loaded, Detection.app=None, veto skipped).
REID_INTRACK_VETO_ENABLED  = env_bool("REID_INTRACK_VETO_ENABLED", False)  # master gate for the §3 in-track veto
# NET-NEGATIVE — default flipped True->False 2026-07-16 (session 33 verdict §13). Re-measured on the FIXED
# veto (the §3.5 det-side normalization bug voided the earlier ON numbers): no purity gain (impure flat
# 19->20/21/20) and frags monotonically WORSE with the floor (OFF 4.071 -> 4.143/4.286/4.429 @ 0.70/0.75/0.80)
# — the veto over-fragments (base tracklets 80->92/95/97) faster than the multicut re-stitches. HARM=0
# throughout, so this is a fragmentation cost, not a harm. NO floor beats OFF. The 4.64->4.07 gain belongs to
# §6 + ORU + Part-A + WS-merge, NOT §3. The normalization FIX is KEPT (code is correct; the lever doesn't pay
# off at 502 vetoes / ~4% for ~13 target swaps). A future §3 needs a much tighter scope (higher maturity gate /
# occlusion-only / far lower veto rate), not a global per-frame veto.
# DISTINCT DERIVED FLOOR — NOT REID_APP_SIM_FLOOR (0.9098). This is an in-track confident-mismatch BREAK, a
# different task/distribution from the cross-tracklet re-acq ACCEPT: the audit measured self~0.91 vs cross~0.66,
# so the break floor sits well below the re-acq floor. Derived by sweep {0.70, 0.75, 0.80}, picking the value
# that maximizes occlusion-swap-break at ZERO good-track breaks (a bad crop must never break a good track).
# See docs/data/changes/2026-07-13_session32_s3_intrack_report.md for the sweep. On a masked-NaN abstain WITH
# descriptors on both sides, the unmasked cosine (REID_APP_UNMASKED_FLOOR semantics) is compared against THIS
# floor via the shared masked_cosine_with_unmasked_fallback helper.
REID_INTRACK_VETO_FLOOR    = float(env("REID_INTRACK_VETO_FLOOR", "0.75"))  # derived; sweep-selected

# --- §9.3 appearance term in the Stage-3 MATCH (default-OFF => byte-identical) ---
# The ONLY owner-confirmed purity defect (track 8) is a Stage-3 match-time swap onto a same-kit player at a
# crossing: geometry-only Hungarian picks the geometrically-optimal (wrong) box. §9.3 adds appearance to the
# ASSIGNMENT cost (G + λ·A) so appearance breaks near-tied crossings, but keeps ACCEPTANCE on geometry ALONE
# (G ≤ 1-iou_thresh, unchanged) — so unlike the §3 VETO it can NEVER reject a good geometric match and cannot
# over-fragment. A[i,j] = 1-cos(track_app, det_app) only for mature tracks (>= STAGE3_APP_MATCH_MIN_AGE
# descriptors) with a descriptor both sides and a non-abstaining masked cosine, else 0 (appearance says
# nothing). λ SMALL so geometry dominates and appearance only tips ties (same-kit appearance is weak — the
# confirmed swap only dipped to 0.789). OFF or λ=0 => A never added => byte-identical. Reuses the §3/§4b
# appearance math (aggregate_track_parts + masked_cosine_with_unmasked_fallback). SPEC:
# docs/data/changes/2026-07-19_session34_SPEC_stage3_app_match.md.
STAGE3_APP_MATCH_ENABLED   = env_bool("STAGE3_APP_MATCH_ENABLED", False)                    # master gate
STAGE3_APP_MATCH_LAMBDA    = float(env("STAGE3_APP_MATCH_LAMBDA", "0.0"))                   # appearance weight in assign cost (0 = inactive)
STAGE3_APP_MATCH_MIN_AGE   = int(env("STAGE3_APP_MATCH_MIN_AGE", str(REID_APP_MIN_TRACK_AGE)))  # maturity gate (reuse §3/§4)

# --- G1 / arm-4b appearance-LED casual connector (Stage-6 additive PROPOSER) ---
# X1 (2026-07-03) proved arm-4b: appearance PROPOSES tracklet stitches ranked by arm-E cosine >= floor;
# geometry only VETOES via the generous stabilized-distance GATE. 92% owner-label ranking, HARM=1,
# collapses 83->65 labelled IDs, abstains on all 27 NONE. This is a SEPARATE additive proposer from the
# §4b VETO consumer (REID_APP_CONSUMER_ENABLED) sharing the same Stage-6 call site: the veto blocks bad
# geometric stitches (+tracks), this proposer ADDS good appearance stitches geometry structurally cannot
# score (42% of true casual matches temporally OVERLAP the predecessor -> score_pair returns None). It does
# NOT re-weight the geometric stitcher and carries NO neg-graph / temporal-overlap veto and NO lambda-blend
# (all three measured monotone-worse — X1 §3/§6). Default-OFF => Stage-6 stays BYTE-IDENTICAL. CASUAL only:
# JERSEY_MODE=True force-disables it (same-kit at chance, session-24). Reuses REID_APP_SIM_FLOOR (0.9098,
# swin6 Youden-J). LG1: the appearance arm is now the in-domain, license-clean swin6 (#8) — model-side clean
# (timm-MIT + football, Part C.4). Default-OFF stays compliant; turning it ON is the arm that unblocks
# commercial-ON once its discrimination is production-ready (the occ-duke CC-BY-NC B9 warning no longer fires).
# Flipped ON per session-30 DISPATCH_flip_appearance_ON.md (2026-07-11). Ship-gate LOCKED.
AFLINK_APP_LEAD_ENABLED    = env_bool("AFLINK_APP_LEAD_ENABLED", True)    # master gate for the arm-4b proposer
AFLINK_APP_MAX_GAP_FRAMES  = int(env("AFLINK_APP_MAX_GAP_FRAMES", str(AFLINK_MAX_GAP_FRAMES)))  # reuse AFLink gap (60)
# GATE = generous stabilized-distance VETO ceiling. X1 §2: p95 of stabilized centroid distance over the 26
# unique owner-TRUE (pred,pick) pairs = 873.5px. It is deliberately generous (well above ORB-GMC drift =
# 33px @ 60f), so it is applied on RAW pixel centroids here — X1 §4/§6 demoted stabilized-coordinate wiring
# (stabilized geometry = 18%, below raw 29%); with drift << GATE, raw == stabilized for the veto decision.
AFLINK_APP_STAB_GATE_PX    = float(env("AFLINK_APP_STAB_GATE_PX", "873.5"))

# --- G1 crop-quality gate (Stage-2b producer MEASURES, Stage-6 consumer DROPS + floors) ---
# First FIX in the G1 line (FINDINGS §28.3). Owner eyeball (§28.1) confirmed A1's multi-person flag
# catches REAL two-players-in-one-box crops; A1 measured 2.8-9.4% of production embed inputs low-quality
# (dominant = multi-person via containment). This gate isolates those crops so per-track appearance
# aggregates are computed from clean crops. Built across the 2b/6 seam (owner correction 2026-07-06,
# retiring the spec's "producer-path only" clause): Stage 2b has the pixels (blur) but no track_id;
# Stage 6 build_track_appearance has the track_id (for the X3 per-track min-kept floor) but is numpy-only.
#   - REID_CROP_GATE_ENABLED=False (default) => Stage-2b output BYTE-IDENTICAL (no gate columns) AND
#     Stage-6 behaviour byte-identical (columns absent => existing path). This is the §4a / C1 discipline.
# Default thresholds = A1's MEDIAN category operating point (a1_crop_quality_audit.py:BLUR_CAT_THRESH=50,
# TRUNC_CAT_THRESH=0.2, IOU_CAT_THRESH=0.3, CONT_CAT_THRESH=0.5), which is the sheet the owner eyeballed;
# they reproduce A1's ~9% multi-person fraction. All owner-retunable without a code change.
REID_CROP_GATE_ENABLED           = env_bool("REID_CROP_GATE_ENABLED", False)   # master gate
REID_CROP_GATE_BLUR_VAR_MIN      = float(env("REID_CROP_GATE_BLUR_VAR_MIN", "50.0"))   # flag if Laplacian var < this (A1 BLUR_CAT_THRESH)
REID_CROP_GATE_TRUNC_FRAC_MAX    = float(env("REID_CROP_GATE_TRUNC_FRAC_MAX", "0.2"))  # flag if frac-outside-frame > this (A1 TRUNC_CAT_THRESH)
REID_CROP_GATE_MIN_HEIGHT        = int(env("REID_CROP_GATE_MIN_HEIGHT", "96"))         # flag if bbox_h < this (== REID_MIN_BBOX_H; embedded crops already pass this, so inert at default)
REID_CROP_GATE_IOU_THRESH        = float(env("REID_CROP_GATE_IOU_THRESH", "0.3"))      # multi-person: same-frame det IoU >= this (A1 IOU_CAT_THRESH)
REID_CROP_GATE_CONTAINMENT_THRESH = float(env("REID_CROP_GATE_CONTAINMENT_THRESH", "0.5"))  # multi-person: containment >= this (A1 CONT_CAT_THRESH)
# X3 VOLUME FLOOR (FINDINGS §20.6): all-frame mean = 92%, but top-K reductions collapse to 66% — temporal
# averaging over VOLUME is the signal in this low-SNR same-kit domain. So the gate is a QUALITY-FLOOR, not a
# hard drop-all-flagged: if dropping flagged crops would take a track below MIN_KEPT, keep the least-bad
# flagged crops up to the floor rather than starving the track (applied Stage-6, per track_id).
REID_CROP_GATE_MIN_KEPT          = int(env("REID_CROP_GATE_MIN_KEPT", "10"))
# BACKGROUND ARM — WIRED 2026-07-16 (session 33, 1e). Was a stubbed no-op pending the HSV recal (A1's fixed
# mask lit on neon KIT not pitch => "0% background" was a proxy failure, §28.2). The recal landed: the arm now
# routes through the adaptive turf mask (_build_turf_mask_adaptive) + a MEASURED per-game colour profile,
# flagging a crop whose turf fraction exceeds MAX_TURF_FRAC (turf-dominant crop => the player is a small part
# of its own box => a poor descriptor input).
# Default-OFF => crop_gate_measure BYTE-IDENTICAL (flag_bg is hard-False and no profile is loaded).
REID_CROP_GATE_BACKGROUND_ENABLED = env_bool("REID_CROP_GATE_BACKGROUND_ENABLED", False)
# Path to the sample_turf_profile.py profile JSON. REQUIRED when the background arm is ON — the arm
# loud-raises rather than silently no-op'ing, because a silently-inert quality gate is exactly the §28.2
# proxy failure that produced the bogus "0% background" number. Use the CLEAN-REGION (center) profile whose
# `variance_flag` is false; the arm REFUSES a profile with variance_flag=true (the sampler's own contract:
# "Trust median_hsv only when variance_flag is false"). Accepted v3 clean-region profile for the test_1 clip:
# data/experiments/run_armE_local_test/game_turf_profile_trustworthy.json (region=center, median_hsv=[68,48,89],
# variance_flag=false). Its region="all" sibling is variance_flag=TRUE (hue_std 37 / sat_std 68 — corners caught
# crowd/boards) and is deliberately NOT the one to wire.
REID_TURF_PROFILE_PATH = env("REID_TURF_PROFILE_PATH", "")
# ⚠️ UNMEASURED PLACEHOLDER — NOT a derived number. Turf-dominance has never been scored against owner labels,
# so this is a starting point for the Phase-2 sweep, not a validated operating point. A tight player bbox is
# legitimately part turf (gaps between limbs), so the flag must only catch turf-DOMINANT crops. Sweep this
# (e.g. {0.55, 0.65, 0.75}) against score_labels/HARM before the arm is ever flipped ON in production.
REID_CROP_GATE_BACKGROUND_MAX_TURF_FRAC = float(env("REID_CROP_GATE_BACKGROUND_MAX_TURF_FRAC", "0.65"))

# ADAPTIVE TURF MASK margins (FINDINGS §28.5 / §OWN-3) — used ONLY by the additive, unreferenced
# _build_turf_mask_adaptive() in crop_gate.py + the sample_turf_profile.py probe. A fixed HSV box cannot
# separate neon-lime kit from turf (they are adjacent in HSV, §OWN-1); the replacement measures per-game
# turf median H/S/V from the footage and builds the mask around it, so kit auto-excludes via the S cap.
# These margins are owner-retunable (no code edit). NOTHING on the shipped gate path reads them; the
# background arm is still REID_CROP_GATE_BACKGROUND_ENABLED default-OFF + stubbed. Pipeline byte-identical.
# Margins RETUNED 2026-07-07 on owner feedback ("mask off the shirt, grass covered — just not fully"):
# widened S/V so the window catches sunlit/shadowed grass variation while the S CAP (145) still excludes
# neon kit (kit S≈160-200), verified on calibration_hsv_sheet_v3.png. V floor stays off 0 (med89-80=9) to
# avoid painting dark shadows/clothing across the population. Spec's initial guess was H15/S40/V50/comp0.015.
REID_TURF_ADAPTIVE_H_MARGIN        = int(env("REID_TURF_ADAPTIVE_H_MARGIN", "16"))     # H ∈ [med±this] (OpenCV 0-179)
REID_TURF_ADAPTIVE_S_MARGIN        = int(env("REID_TURF_ADAPTIVE_S_MARGIN", "58"))     # S lower = med-this; S upper = med+this (then capped)
REID_TURF_ADAPTIVE_S_CAP           = int(env("REID_TURF_ADAPTIVE_S_CAP", "145"))       # S upper hard cap — excludes neon kit at S≈160-200
REID_TURF_ADAPTIVE_V_MARGIN        = int(env("REID_TURF_ADAPTIVE_V_MARGIN", "80"))     # V ∈ [med±this]
REID_TURF_ADAPTIVE_MIN_COMPONENT_FRAC = float(env("REID_TURF_ADAPTIVE_MIN_COMPONENT_FRAC", "0.010"))  # drop mask components < this frac of crop area

# --- Stage 5c: tracklet-purity SPLIT pass (Phase-1 #2; post Stage-5 merge, pre Stage-6 AFLink) ---
# Root cause: phase0 I0-2 measured 27/77 testable Stage-5 tracklets IMPURE (>=2 identities) under swin6 —
# 20 Stage-3/4 mid-track swaps + 7 Stage-5 merges, all tripping a co-present veto (hallucinated overlaps).
# The GTA-style post-hoc SPLITTER (FINDINGS §8) cuts a tracklet at its deepest appearance seam so Stage-6
# re-stitches PURE fragments and rebuilds the neg-graph on pure tracklets. Seam detection reuses the
# SHIPPED aggregate_track_parts + masked_mean_cosine (identical to the I0-2 probe).
#   - STAGE5_SPLIT_ENABLED=False (default) => no split file written AND Stage 6 reads stage_5 unchanged =>
#     pipeline BYTE-IDENTICAL (new log lines only). This is the §4a / C1 discipline.
# Conservative default threshold 0.80 = the high-confidence impure band (I0-2: the 0.85-0.91 band is
# SUSPECT — a single player through hard pose/occlusion can dip there — so the owner eyeballs the sweep
# {0.80,0.85,0.90} in track_explorer before any ON flip). Later segment gets a 300000+ id (distinct from
# Stage-5's 200000+ orphans). Single 2-split per tracklet (the measured 27 are 2-identity); >2-identity
# tracklets (both halves still < floor) are LOGGED for a follow-up recurse pass.
STAGE5_SPLIT_ENABLED        = env_bool("STAGE5_SPLIT_ENABLED", False)                 # master gate
STAGE5_SPLIT_THRESHOLD      = float(env("STAGE5_SPLIT_THRESHOLD", "0.80"))            # split if deepest seam cos < this
STAGE5_SPLIT_MIN_DETS       = int(env("STAGE5_SPLIT_MIN_DETS", "12"))                 # only test tracklets with >= this many embed-valid dets
STAGE5_SPLIT_MIN_SIDE       = int(env("STAGE5_SPLIT_MIN_SIDE", "5"))                  # each seam side must carry >= this many dets
STAGE5_SPLIT_NEW_ID_START   = int(env("STAGE5_SPLIT_NEW_ID_START", "300001"))         # new-id namespace for later segments (distinct from 200000+ orphans)
# INPUT-PREP (#3 multi-person post-filter): exclude crop-flagged dets from the seam aggregation so a bad
# multi-person crop cannot corrupt a seam half. Sourced (priority): (1) crop columns already in the
# embeddings parquet (REID_CROP_GATE_ENABLED producer run) via load_crop_gate; else (2) this optional
# precomputed crop-flags parquet (frame_id/det_idx/crop_flagged), e.g. the phase0 i03 table; else (3) no
# filter (loud INFO). Empty (default) + no columns => no filter (seam uses all embed-valid crops). The
# per-tracklet min-kept floor reuses REID_CROP_GATE_MIN_KEPT so filtering never starves a split candidate.
STAGE5_SPLIT_CROP_FLAGS_PATH = env("STAGE5_SPLIT_CROP_FLAGS_PATH", "")

# --- scoped-#1: split-provenance re-stitch reach (Stage-6 appearance-led proposer) ---
# The #2 split makes PURE fragments the connector cannot reassemble under the global 0.9098 floor + 60f
# ceiling (phase1_2 REPORT: floor_rej 262-289, frags WORSE). This policy loosens the floor/ceiling ONLY for
# candidate pairs where >=1 side is a split-derived fragment (stage_5c_split_provenance.json), leaving the
# general population BYTE-IDENTICAL (global floor + ceiling). A split's own two halves are HARD-VETOED via
# the forbidden-pair map (never undo a split). Stab gate unchanged (I0-1: non-binding). Scoped STRICTLY to
# split provenance; NO widening past 240f (owner (a) P2 wall). Default-OFF => inert / byte-identical.
# DISPATCH: 2026-07-11_session30_DISPATCH_phase1_scoped1_restitch.md.
SPLIT_RESTITCH_ENABLED  = env_bool("SPLIT_RESTITCH_ENABLED", False)              # master gate (needs STAGE5_SPLIT_ENABLED)
SPLIT_RESTITCH_FLOOR    = float(env("SPLIT_RESTITCH_FLOOR", "0.86"))             # scoped cosine floor for split-provenance pairs (< global 0.9098)
SPLIT_RESTITCH_MAX_GAP  = int(env("SPLIT_RESTITCH_MAX_GAP", "150"))             # scoped max gap frames for split-provenance pairs (<= 240 P2 wall)

# --- PURITY metric (session-34 SPEC; MEASUREMENT-ONLY, read-only over parquets — no pipeline effect) ---
# Purity = confirmed ID-switches per LONG track, over tracks with >= PURITY_LONG_TRACK_MIN_F original-detection
# frames (the 15 tracks that carry 91.4% of rows for 14 players). A two-arm UNION detector FLAGS long tracks
# for owner review; nothing here is consumed by the shipped pipeline. Values inherited from a shipped constant
# REFERENCE it (spec §6: no re-hardcode). Read by scripts/pod_purity.py only.
PURITY_LONG_TRACK_MIN_F  = int(env("PURITY_LONG_TRACK_MIN_F", "300"))            # long-track floor (original-det frames)
PURITY_SEAM_THRESHOLD    = float(env("PURITY_SEAM_THRESHOLD", str(STAGE5_SPLIT_THRESHOLD)))  # arm-1 seam flag if deepest cos < this (= splitter 0.80)
PURITY_CROSSING_IOU      = float(env("PURITY_CROSSING_IOU", "0.3"))             # arm-2 crossing IoU (T1's IOU_CROSS)
PURITY_TELEPORT_H_MULT   = float(env("PURITY_TELEPORT_H_MULT", "0.5"))          # arm-2 teleport magnitude gate: step >= this x box-height (T1's TAU_H player-scale)
PURITY_TELEPORT_N_MED    = int(env("PURITY_TELEPORT_N_MED", "5"))               # arm-2 velocity-anomaly gate: step > this x per-track median step (T1's N_MED)
PURITY_MONTAGE_WINDOW_F  = int(env("PURITY_MONTAGE_WINDOW_F", "30"))            # montage half-window (frames each side of the switch frame)

# ReID weight-integrity registry — SINGLE SOURCE for Stage-2b load-time verify and
# scripts/setup_reid_weights.py unattended pull. `size` = exact bytes; `sha256_head` = first 16
# hex of sha256(file). These are integrity constants (NOT tunables) — loud-fail on mismatch.
# `md5` is the real Zenodo MD5 where known (prtreid/hrnet); None where we only hold size+sha (arms;
# no fabricated MD5). `gdrive_id` / `url` are the unattended download sources.
REID_WEIGHT_REGISTRY = {
    "prtreid": {
        "path": REID_MODEL_PATH,            "size": 396287605, "sha256_head": "1304562c4c930a4a",
        "md5": "9633825232bc89f23a94522c5561650e",
        "url": "https://zenodo.org/records/10653453/files/prtreid-soccernet-baseline.pth.tar",
        "gdrive_id": None,
    },
    "hrnet": {
        "path": REID_HRNET_PATH,            "size": 165587602, "sha256_head": "dc9eeb4f307e3f9b",
        "md5": "58ea12b0420aa3adaa2f74114c9f9721",
        "url": "https://zenodo.org/records/10604211/files/hrnetv2_w32_imagenet_pretrained.pth",
        "gdrive_id": "1khN6jU34Ti8XdhTgSkZueo05KZG4DJhd",
    },
    "bpbreid_duke5": {
        "path": REID_BPBREID_DUKE5_PATH,    "size": 455041192, "sha256_head": "5677d0b2646682d9",
        "md5": None, "url": None, "gdrive_id": "1l0pe1l-auyAfnP7lYgRbh51b1m2waHm9",
    },
    "bpbreid_occduke8": {
        "path": REID_BPBREID_OCCDUKE8_PATH, "size": 472430806, "sha256_head": "96aa67300880df45",
        "md5": None, "url": None, "gdrive_id": "1o12pu04q52vZaqkNZ6gC1RGz6VVATlsb",
    },
    # §9 Swin-B 6-part cross-split checkpoints (epoch-120). size+sha256_head measured on disk
    # (session29 compat smoke). No gdrive/url — owner places these on the producer pod (see runbook).
    "bpbreid_swin6_from_test1": {
        "path": REID_BPBREID_SWIN6_FROM_TEST1_PATH, "size": 1064155593, "sha256_head": "85109f077cb052ac",
        "md5": None, "url": None, "gdrive_id": None,
    },
    "bpbreid_swin6_from_test2": {
        "path": REID_BPBREID_SWIN6_FROM_TEST2_PATH, "size": 1064155593, "sha256_head": "cd35ec475d54ea68",
        "md5": None, "url": None, "gdrive_id": None,
    },
    "bpbreid_swin6_candidate": {
        "path": REID_BPBREID_SWIN6_CANDIDATE_PATH,
        "size": REID_BPBREID_SWIN6_CANDIDATE_SIZE,
        "sha256_head": REID_BPBREID_SWIN6_CANDIDATE_SHA256_HEAD,
        "sha256_full": REID_BPBREID_SWIN6_CANDIDATE_SHA256,
        "md5": None,
        "url": None,
        "gdrive_id": None,
    },
}
# REID_BACKEND -> player-model weight key. HRNet-W32 backbone is required for the HRNet arms
# (prtreid/duke5/occduke8) but NOT for the Swin-B arms (see REID_SWIN_BACKENDS below).
REID_BACKEND_WEIGHT = {
    "prtreid":          "prtreid",
    "bpbreid_duke5":    "bpbreid_duke5",
    "bpbreid_occduke8": "bpbreid_occduke8",
    "bpbreid_swin6_from_test1": "bpbreid_swin6_from_test1",
    "bpbreid_swin6_from_test2": "bpbreid_swin6_from_test2",
    "bpbreid_swin6_candidate":  "bpbreid_swin6_candidate",
}
# Swin-B backbone arms — these DO NOT use the HRNet weight and register a timm Swin backbone in
# prtreid's factory at load (src/exp_det_track/reid_swin_backbone.py). Stage-2b uses this set to
# skip the HRNet integrity check for these backends.
REID_SWIN_BACKENDS = {"bpbreid_swin6_from_test1", "bpbreid_swin6_from_test2", "bpbreid_swin6_candidate"}

# --- Negative graph (§5) — shared mutual-exclusion structure ---
# Two confirmed tracks co-existing > NEG_GRAPH_MIN_OVERLAP frames cannot share an
# identity (HARD infeasibility). Built once, consumed at §3 (in-tracker re-acq) +
# §4 (AFLink stitch) ONLY — NOT Stage-5 (Session-20 DECISION A). DORMANT until a
# consumer is wired: NEG_GRAPH_ENABLED=False ⇒ nothing builds/consumes a neg-graph.
NEG_GRAPH_ENABLED       = env_bool("NEG_GRAPH_ENABLED", False)
NEG_GRAPH_MIN_OVERLAP   = int(env("NEG_GRAPH_MIN_OVERLAP", "3"))   # edge when shared frames strictly > this

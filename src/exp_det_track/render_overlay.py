"""
render_overlay.py  (v2)
=======================
Renders stage_9_final.parquet as a bounding-box overlay on the source video.

Visual design
-------------
  • Each track_id gets a unique, vivid HSV-spread color.
  • Track ID text is large and bold above the box.
  • A smaller info line shows:  c=<conf>  tc=<tc>  [source]
  • Synthetic/backfilled boxes get a dashed border in addition to their track color.

ID-event system
---------------
  Events are pre-computed from the parquet before rendering:
    - EMERGE  : first frame a track_id appears
    - GONE    : frame after the last frame a track_id appears (estimated death)

  On the event frame (and for FLASH_FRAMES after it):
    • The box gets a thick bright pulsing outer ring
    • A semi-transparent colored tint is drawn inside the box
    • Flash decays over FLASH_FRAMES (opacity ramps down)

Event HUD (bottom-right panel)
-------------------------------
  Shows the last MAX_EVENT_LOG recent events with:
    [EMERGE] #7  @ f=142
    [GONE  ] #3  @ f=288
  … so you can pause the video at the listed frame to inspect.

Main HUD (top-left)
-------------------
  Frame: 142   |   Tracks: 18   |   Synthetic: 3
  Events this frame: EMERGE #7, GONE #3

Usage
-----
  cd d:\\SportsAlgo\\workspace\\football_vision

  python -m src.exp_det_track.render_overlay ^
      --exp-id exp_t1000_1088 ^
      --video  data/test/test_1.mp4 ^
      --out    data/test/test_1_overlay_v2.mp4

  Optional flags:
      --flash-frames 25     frames the highlight stays (default 25 = 1 s at 25 fps)
      --scale       0.5     resize for preview
      --codec       mp4v    FourCC (use avc1 for H.264)
      --end-frame   300     partial render for quick check
"""
from __future__ import annotations

import argparse
import colorsys
import hashlib
import os
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple

import cv2
import json
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Repo root
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
FLASH_FRAMES_DEFAULT   = 25          # frames the event highlight persists
MAX_EVENT_LOG          = 12          # lines in the event HUD panel
EVENT_LOG_KEEP         = 120         # how many past events to keep in the live log

# Fonts
_ID_FONT               = cv2.FONT_HERSHEY_DUPLEX    # bold-ish
_ID_SCALE              = 0.80                        # big track-ID text
_ID_THICKNESS          = 2
_INFO_FONT             = cv2.FONT_HERSHEY_SIMPLEX
_INFO_SCALE            = 0.40
_INFO_THICKNESS        = 1
_HUD_FONT              = cv2.FONT_HERSHEY_SIMPLEX
_HUD_SCALE             = 0.48
_HUD_THICKNESS         = 1

# Box
_BOX_THICKNESS_NORMAL  = 2
_BOX_THICKNESS_FLASH   = 5          # thick ring while flashing

# box_source → dash pattern (pixels on, pixels off).  None = solid.
_SOURCE_DASH: Dict[str, None | Tuple[int, int]] = {
    "original": None,
    "interp":   (12, 6),
    "kalman":   (8, 4),
    "optflow":  (4, 3),
}

# Event label colors (BGR)
_COL_EMERGE = (60,  230, 60)     # green
_COL_GONE   = (60,  60,  230)    # red-ish

# HUD panel BG
_HUD_BG     = (18, 18, 18)
_HUD_ALPHA  = 0.60

# Cause badge font
_CAUSE_FONT      = cv2.FONT_HERSHEY_SIMPLEX
_CAUSE_SCALE     = 0.38
_CAUSE_THICKNESS = 1


# ---------------------------------------------------------------------------
# Palette — unique color per track_id
# ---------------------------------------------------------------------------

def _track_color(track_id: int) -> Tuple[int, int, int]:
    """Deterministic vivid BGR color from track_id via golden-ratio HSV spread."""
    GOLDEN = 0.6180339887
    hue = (track_id * GOLDEN) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    return (int(b * 255), int(g * 255), int(r * 255))   # BGR


_AMBIGUOUS_COLOR = (40, 40, 230)  # BGR red: explicit conflict, never a per-player colour


def identity_box_color(id_info: Optional[Dict[str, Any]], identity_active: bool, track_id: int) -> Tuple[int, int, int]:
    """Box colour contract (Phase 5): one colour per VERIFIED roster player or per PROVISIONAL canonical identity;
    AMBIGUOUS is a fixed conflict colour; candidates and unknown tracks never get a player colour."""
    status = (id_info or {}).get("status")
    if status == "VERIFIED" and id_info.get("canonical_player_id"):
        return _canonical_color(str(id_info["canonical_player_id"]))
    if status == "PROVISIONAL" and id_info.get("canonical_identity_id"):
        return _canonical_color(str(id_info["canonical_identity_id"]))
    if status == "AMBIGUOUS":
        return _AMBIGUOUS_COLOR
    if status in PROPOSAL_STATUSES and id_info.get("proposal_group_id"):
        # Phase 8B: machine proposal groups get their own colour space (never a canonical / roster colour).
        return _canonical_color("proposal:" + str(id_info["proposal_group_id"]))
    if status == "CANDIDATE":
        return (220, 175, 45)
    if identity_active:
        return (120, 130, 145)
    return _track_color(track_id)


# Phase 8B machine-proposal overlay statuses (PROPOSED video mode). Never VERIFIED, never a canonical P-number.
PROPOSAL_STATUSES = ("PROPOSED", "PROPOSED_REVIEW_REQUIRED", "PROPOSED_EXTENSION", "PROPOSAL_AUTHORITATIVE_MEMBER")
_IDENTITY_DRAW_RANK = {"VERIFIED": 2, "PROVISIONAL": 2, "AMBIGUOUS": 2, "CANDIDATE": 1,
                       **{status: 2 for status in PROPOSAL_STATUSES}}


def identity_draw_order(rows: List[Any], identity_tracks: Dict[str, Any]) -> List[Any]:
    """Draw order for one frame (Phase 7A): unresolved boxes first, display-only candidates next, canonical identities
    (VERIFIED / PROVISIONAL / AMBIGUOUS) last, so a later unresolved label pill can never cover a persistent identity
    label. Stable within a rank (Stage 9 row order); only the painting order changes, never a box, label or colour."""
    return sorted(rows, key=lambda r: _IDENTITY_DRAW_RANK.get(
        (identity_tracks.get(str(int(r.track_id))) or {}).get("status"), 0))


def identity_label_lines(id_info: Optional[Dict[str, Any]], track_id: int, conf: float, source: str,
                         cause_suffix: str = "") -> Tuple[str, str]:
    """(identity line, info line) for an identity-mapped box. The Stage 9 track ID is always shown."""
    id_status = (id_info or {}).get("status") or "UNKNOWN"
    number = (id_info or {}).get("display_player_number")
    if id_status == "VERIFIED" and id_info:
        disp = id_info.get("display_name") or id_info.get("player_name") or "Player"
        cid = id_info.get("canonical_player_id") or ""
        id_text = f"{disp} | P{number}" if number is not None else f"{disp} | {cid}"
        gap_s = id_info.get("gap_seconds")
        reapp_tag = (f" | REAPPEAR +{float(gap_s):.1f}s"
                     if id_info.get("is_reappearance") and gap_s is not None else "")
        return id_text, f"TRACKLET ID: #{track_id} | VERIFIED{reapp_tag}"
    if id_status == "PROVISIONAL" and id_info:
        gap_s = id_info.get("gap_seconds")
        reapp_tag = (f" | REAPPEAR +{float(gap_s):.1f}s"
                     if id_info.get("is_reappearance") and gap_s is not None else "")
        return f"P{number} | UNVERIFIED", f"TRACKLET ID: #{track_id} | PROVISIONAL{reapp_tag}"
    if id_status == "AMBIGUOUS" and id_info:
        return f"P{number}? | CONFLICT", f"TRACKLET ID: #{track_id} | AMBIGUOUS - NEEDS REVIEW"
    if id_status in PROPOSAL_STATUSES and id_info:
        label = id_info.get("proposal_label") or "G?"
        gap_s = id_info.get("gap_seconds")
        reapp_tag = (f" | REAPPEAR +{float(gap_s):.1f}s" if id_info.get("is_reappearance") and gap_s is not None else "")
        text = {"PROPOSED": "PROPOSED", "PROPOSED_REVIEW_REQUIRED": "REVIEW REQUIRED",
                "PROPOSED_EXTENSION": "PROPOSED EXTENSION", "PROPOSAL_AUTHORITATIVE_MEMBER": "HUMAN-LINKED MEMBER"}[id_status]
        return f"{label} | {text}", f"TRACKLET ID: #{track_id} | MACHINE PROPOSAL{reapp_tag}"
    if id_status == "CANDIDATE" and id_info:
        cand_lbl = id_info.get("candidate_label") or "Match"
        sim_val = id_info.get("candidate_similarity")
        sim_str = f" | sim={float(sim_val):.3f}" if sim_val is not None else ""
        return f"CANDIDATE: {cand_lbl} | UNVERIFIED", f"TRACKLET ID: #{track_id}{sim_str}"
    return "UNKNOWN / UNASSIGNED", f"TRACKLET ID: #{track_id}  c={conf:.2f} [{source}]{cause_suffix}"


def _canonical_color(canonical_player_id: str) -> Tuple[int, int, int]:
    """Deterministic vivid BGR color shared by every tracklet assigned to canonical_player_id."""
    digest = int(hashlib.sha256(canonical_player_id.encode("utf-8")).hexdigest()[:8], 16)
    GOLDEN = 0.6180339887
    hue = (digest * GOLDEN) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.88, 0.95)
    return (int(b * 255), int(g * 255), int(r * 255))


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def _rect_dashed(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int,
    dash_on: int,
    dash_off: int,
) -> None:
    """Draw a dashed rectangle."""
    x1, y1 = pt1
    x2, y2 = pt2
    segments = [
        ((x1, y1), (x2, y1)),  # top
        ((x2, y1), (x2, y2)),  # right
        ((x2, y2), (x1, y2)),  # bottom
        ((x1, y2), (x1, y1)),  # left
    ]
    for (sx, sy), (ex, ey) in segments:
        dx, dy = ex - sx, ey - sy
        length = max(1, int(np.hypot(dx, dy)))
        nx, ny = dx / length, dy / length
        pos = 0
        drawing = True
        while pos < length:
            seg_len = min(dash_on if drawing else dash_off, length - pos)
            if drawing:
                ax = int(sx + nx * pos)
                ay = int(sy + ny * pos)
                bx = int(sx + nx * (pos + seg_len))
                by = int(sy + ny * (pos + seg_len))
                cv2.line(img, (ax, ay), (bx, by), color, thickness, cv2.LINE_AA)
            pos += seg_len
            drawing = not drawing


def _draw_box(
    frame: np.ndarray,
    x1: int, y1: int, x2: int, y2: int,
    color: Tuple[int, int, int],
    track_id: int,
    conf: float,
    tc: float,
    source: str,
    flash_alpha: float,          # 0.0 = no flash, 1.0 = full flash
    scale: float,
    flash_color: Optional[Tuple[int, int, int]] = None,  # override for cause color
    cause_badge: Optional[str] = None,                   # e.g. "OCCL", "PAN"
    identity_info: Optional[Dict[str, Any]] = None,
    identity_active: bool = False,
) -> None:
    h_img, w_img = frame.shape[:2]

    # --- Flash: tinted fill + thick outer ring ---
    if flash_alpha > 0.0:
        # Use cause-specific color for ring if provided
        ring_base  = flash_color if flash_color is not None else color
        ring_color = tuple(min(255, c + 80) for c in ring_base)
        overlay = frame.copy()
        # tinted fill with ring_base tint
        cv2.rectangle(overlay, (x1, y1), (x2, y2), ring_base, -1)
        cv2.addWeighted(overlay, flash_alpha * 0.22, frame, 1 - flash_alpha * 0.22, 0, frame)
        # thick bright outer ring
        cv2.rectangle(frame, (x1, y1), (x2, y2), ring_color, _BOX_THICKNESS_FLASH, cv2.LINE_AA)

    # --- Normal box (solid or dashed) ---
    dash = _SOURCE_DASH.get(source)
    if dash is None:
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, _BOX_THICKNESS_NORMAL, cv2.LINE_AA)
    else:
        _rect_dashed(frame, (x1, y1), (x2, y2), color, _BOX_THICKNESS_NORMAL, dash[0], dash[1])

    cause_suffix = f"  [{cause_badge}]" if cause_badge else ""
    if identity_active:
        id_text, info_text = identity_label_lines(identity_info, track_id, conf, source, cause_suffix)
        id_scale = 0.56
        id_thickness = 2
    else:
        # Legacy track-only header when no identity map is supplied
        id_text = f"#{track_id}"
        info_text = f"c={conf:.2f}  tc={tc:.2f}  [{source}]{cause_suffix}"
        id_scale = _ID_SCALE
        id_thickness = _ID_THICKNESS

    (id_w, id_h), id_base = cv2.getTextSize(id_text, _ID_FONT, id_scale, id_thickness)
    (inf_w, inf_h), inf_base = cv2.getTextSize(info_text, _INFO_FONT, _INFO_SCALE, _INFO_THICKNESS)

    lbl_w = max(id_w, inf_w) + 6
    lbl_h = id_h + id_base + inf_h + inf_base + 10

    # Position: above box, clamp to image top
    lx = max(0, min(x1, max(0, w_img - lbl_w - 1)))
    ly = max(y1 - lbl_h - 2, 0)

    # Background pill
    cv2.rectangle(frame, (lx, ly), (lx + lbl_w, ly + lbl_h), color, -1)
    # Darken for readability
    dark = frame.copy()
    cv2.rectangle(dark, (lx, ly), (lx + lbl_w, ly + lbl_h), (0, 0, 0), -1)
    cv2.addWeighted(dark, 0.35, frame, 0.65, 0, frame)

    # Text color: black on bright bg, white on dark bg
    lum = 0.299 * color[2] + 0.587 * color[1] + 0.114 * color[0]
    txt_col = (0, 0, 0) if lum > 140 else (255, 255, 255)

    # Draw primary identity / track ID
    cv2.putText(
        frame, id_text,
        (lx + 3, ly + id_h + 2),
        _ID_FONT, id_scale, txt_col, id_thickness, cv2.LINE_AA,
    )
    # Draw info
    cv2.putText(
        frame, info_text,
        (lx + 3, ly + id_h + id_base + inf_h + 6),
        _INFO_FONT, _INFO_SCALE, txt_col, _INFO_THICKNESS, cv2.LINE_AA,
    )


def _draw_main_hud(
    frame: np.ndarray,
    frame_idx: int,
    n_tracks: int,
    n_synthetic: int,
    event_strs: List[str],
    identity_summary: Optional[str] = None,
) -> None:
    lines = [
        f"Frame : {frame_idx:>6}",
        f"Tracks: {n_tracks:>6}",
        f"Synth : {n_synthetic:>6}",
    ]
    if identity_summary:
        lines.append(identity_summary)
    if event_strs:
        lines.append("")
        lines.append("-- EVENTS THIS FRAME --")
        lines.extend(event_strs)

    line_h = 22
    pad    = 8
    panel_w = 250
    panel_h = len(lines) * line_h + pad * 2

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), _HUD_BG, -1)
    cv2.addWeighted(overlay, _HUD_ALPHA, frame, 1 - _HUD_ALPHA, 0, frame)

    for i, line in enumerate(lines):
        col = (220, 220, 220)
        if "EMERGE" in line:
            col = _COL_EMERGE
        elif "GONE" in line:
            col = _COL_GONE
        cv2.putText(
            frame, line,
            (pad, pad + (i + 1) * line_h - 4),
            _HUD_FONT, _HUD_SCALE, col, _HUD_THICKNESS, cv2.LINE_AA,
        )


def _draw_event_log(
    frame: np.ndarray,
    log: deque,          # deque of (frame_idx, event_type, track_id, cause_short)
    analysis: Optional[Dict] = None,
) -> None:
    """Bottom-right event log panel — shows last MAX_EVENT_LOG events."""
    h, w = frame.shape[:2]

    lines = []
    for entry in list(log)[-MAX_EVENT_LOG:]:
        fid, etype, tid = entry[0], entry[1], entry[2]
        cause_short = entry[3] if len(entry) > 3 else ""
        marker = "▶ EMERGE" if etype == "emerge" else "✕ GONE  "
        cause_tag = f" ({cause_short})" if cause_short else ""
        lines.append((f"{marker} #{tid:>3}{cause_tag}  @ f={fid}", etype, tid))

    lines = lines[-MAX_EVENT_LOG:]

    line_h = 20
    pad    = 8
    panel_w = 240
    panel_h = len(lines) * line_h + pad * 2 + 22   # +22 for header

    px = w - panel_w - 4
    py = h - panel_h - 4

    overlay = frame.copy()
    cv2.rectangle(overlay, (px, py), (px + panel_w, py + panel_h), _HUD_BG, -1)
    cv2.addWeighted(overlay, _HUD_ALPHA, frame, 1 - _HUD_ALPHA, 0, frame)

    # Header
    cv2.putText(
        frame, "ID EVENT LOG",
        (px + pad, py + pad + 14),
        _HUD_FONT, 0.50, (180, 180, 180), 1, cv2.LINE_AA,
    )

    for i, (txt, etype, tid) in enumerate(lines):
        # Use cause color if analysis available
        if analysis and etype == "emerge" and str(tid) in analysis:
            col_bgr = analysis[str(tid)].get("flash_color_bgr", None)
            col = tuple(col_bgr) if col_bgr else (_COL_EMERGE if etype == "emerge" else _COL_GONE)
        else:
            col = _COL_EMERGE if etype == "emerge" else _COL_GONE
        cv2.putText(
            frame, txt,
            (px + pad, py + 22 + pad + (i + 1) * line_h - 2),
            _HUD_FONT, 0.42, col, 1, cv2.LINE_AA,
        )


# ---------------------------------------------------------------------------
# Pre-compute ID events from parquet
# ---------------------------------------------------------------------------

class IDEvent(NamedTuple):
    frame_id:   int
    event_type: str       # "emerge" | "gone"
    track_id:   int


def _compute_events(df: pd.DataFrame) -> Dict[int, List[IDEvent]]:
    """
    Returns {frame_id: [IDEvent, ...]} mapping.

    emerge  = first frame where a track_id appears
    gone    = frame after the last frame a track_id appears
              (clamped to max frame in data)
    """
    max_frame = int(df["frame_id"].max())

    first = df.groupby("track_id")["frame_id"].min()
    last  = df.groupby("track_id")["frame_id"].max()

    events: Dict[int, List[IDEvent]] = defaultdict(list)

    for tid, fid in first.items():
        events[int(fid)].append(IDEvent(int(fid), "emerge", int(tid)))

    for tid, fid in last.items():
        death_frame = min(int(fid) + 1, max_frame)
        events[death_frame].append(IDEvent(death_frame, "gone", int(tid)))

    return events


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------

def _load_analysis(analysis_path: Optional[str]) -> Optional[Dict]:
    """Load track split analysis JSON produced by analyze_track_splits.py."""
    if not analysis_path:
        return None
    p = Path(analysis_path)
    if not p.exists():
        print(f"[render] WARNING: analysis JSON not found: {p}")
        return None
    with open(p) as f:
        data = json.load(f)
    print(f"[render] Loaded analysis JSON: {p}  ({len(data)} tracks)")
    return data


def _resolve_parquet(exp_id: str) -> Path:
    """Resolve stage_9_final.parquet from the given exp_id.

    Supported layouts (checked in priority order):
    1. exp_id is (or resolves to) an absolute path
       → look for pipeline/stage_9_final.parquet inside it.
    2. exp_id is (or resolves to) an absolute path
       → look for stage_9_final.parquet at its root.
    3. Relative exp_id → _REPO_ROOT/data/experiments/<exp_id>/pipeline/stage_9_final.parquet
       (original / C1-C2 layout).
    4. Relative exp_id → _REPO_ROOT/data/experiments/<exp_id>/stage_9_final.parquet
       (C3 root-level layout).

    Raises FileNotFoundError with a clear diagnostic if none is found.
    """
    candidates: List[Path] = []
    exp_path = Path(exp_id)

    if exp_path.is_absolute():
        # Normalise (resolve any ../.. traversal present in absolute form)
        exp_path = exp_path.resolve()
        candidates.append(exp_path / "pipeline" / "stage_9_final.parquet")
        candidates.append(exp_path / "stage_9_final.parquet")
    else:
        # Support repo-relative local storage paths (e.g. data/sportsalgo_local/matches/.../outputs/job_...)
        repo_rel = (_REPO_ROOT / exp_path).resolve()
        candidates.append(repo_rel / "pipeline" / "stage_9_final.parquet")
        candidates.append(repo_rel / "stage_9_final.parquet")
        # Legacy relative-id resolution (supports relative traversal like ../../../experiments/…)
        resolved = (_REPO_ROOT / "data" / "experiments" / exp_id).resolve()
        candidates.append(resolved / "pipeline" / "stage_9_final.parquet")
        candidates.append(resolved / "stage_9_final.parquet")

    found: List[Path] = [c for c in candidates if c.exists()]
    if len(found) == 0:
        checked = "\n  ".join(str(c) for c in candidates)
        raise FileNotFoundError(
            f"[render] stage_9_final.parquet not found for exp_id={exp_id!r}.\n"
            f"  Checked:\n  {checked}"
        )
    if len(found) > 1:
        print(
            "[render][WARN] Multiple stage_9_final.parquet candidates found; using the first:\n"
            + "\n".join(f"  {'[USED]' if i == 0 else '[SKIP]'} {p}" for i, p in enumerate(found))
        )
    return found[0]


def render(
    exp_id:           str,
    video_path:       str,
    out_path:         str,
    codec:            str                      = "mp4v",
    fps_override:     float                    = 0.0,
    start_frame:      int                      = 0,
    end_frame:        int                      = -1,
    scale:            float                    = 1.0,
    flash_frames:     int                      = FLASH_FRAMES_DEFAULT,
    analysis_path:    Optional[str]            = None,
    identity_overlay: Optional[Dict[str, Any]] = None,
    identity_map_path: Optional[str]           = None,
) -> None:
    analysis = _load_analysis(analysis_path)
    if identity_overlay is None and identity_map_path:
        p_id = Path(identity_map_path)
        if p_id.is_file():
            identity_overlay = json.loads(p_id.read_text(encoding="utf-8"))
    identity_tracks: Dict[str, Dict[str, Any]] = (identity_overlay or {}).get("tracks", {}) if identity_overlay else {}
    identity_active = identity_overlay is not None
    identity_hud = (
        (f"Proposals: {identity_overlay.get('proposal_groups_count', 0)} groups | MACHINE, UNVERIFIED"
         if identity_overlay.get("mapping_mode") == "PROPOSED" else
         f"Canon.: {identity_overlay.get('verified_tracklets_count', 0)} trk / {identity_overlay.get('verified_players_count', 0)} plr")
        if identity_overlay is not None
        else None
    )
    pq_path = _resolve_parquet(exp_id)

    print(f"[render] Loading parquet: {pq_path}")
    df = pd.read_parquet(pq_path)

    required = {"frame_id", "track_id", "x1", "y1", "x2", "y2", "conf", "track_confidence"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"stage_9_final.parquet missing columns: {missing}")
    if "box_source"   not in df.columns: df["box_source"]   = "original"
    if "is_synthetic" not in df.columns: df["is_synthetic"] = False

    df["frame_id"] = df["frame_id"].astype(int)

    # Per-frame lookup
    frame_data: Dict[int, pd.DataFrame] = {
        fid: grp for fid, grp in df.groupby("frame_id")
    }

    # Pre-compute ID events
    id_events = _compute_events(df)
    total_events = sum(len(v) for v in id_events.values())
    print(f"[render] Frames in parquet: {len(frame_data)}   ID events: {total_events}")

    # Print event summary
    emerge_count = sum(1 for evts in id_events.values() for e in evts if e.event_type == "emerge")
    gone_count   = sum(1 for evts in id_events.values() for e in evts if e.event_type == "gone")
    print(f"[render] Emergences: {emerge_count}   Disappearances: {gone_count}")

    # Pending flashes: {track_id: remaining_frames}
    flash_state: Dict[int, int] = {}

    # Rolling event log for HUD panel
    event_log: deque = deque(maxlen=EVENT_LOG_KEEP)

    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    src_fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
    src_w     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_fps = fps_override if fps_override > 0 else src_fps
    out_w   = int(src_w * scale)
    out_h   = int(src_h * scale)
    _end    = total_vid if end_frame < 0 else min(end_frame, total_vid)

    print(f"[render] Source: {src_w}x{src_h} @ {src_fps:.2f} fps  ({total_vid} frames)")
    print(f"[render] Output: {out_w}x{out_h} @ {out_fps:.2f} fps  frames [{start_frame}, {_end})")
    print(f"[render] Output path: {out_path}")

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_file.with_name(f".{out_file.stem}.{os.getpid()}.tmp{out_file.suffix or '.mp4'}")
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(str(tmp_path), fourcc, out_fps, (out_w, out_h))
    if not writer.isOpened():
        cap.release()
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"VideoWriter failed. codec={codec!r}, path={out_path!r}")

    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    processed = 0
    succeeded = False
    try:
        for abs_idx in range(start_frame, _end):
            ret, frame = cap.read()
            if not ret:
                print(f"[render] Video ended early at frame {abs_idx}")
                break

            if scale != 1.0:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

            # --- Process ID events for this frame ---
            this_frame_events: List[IDEvent] = id_events.get(abs_idx, [])
            this_frame_event_strs: List[str] = []

            for evt in this_frame_events:
                flash_state[evt.track_id] = flash_frames
                # Get cause metadata from analysis if available
                cause_short = ""
                if analysis and str(evt.track_id) in analysis:
                    cause_short = analysis[str(evt.track_id)].get("cause_short", "")
                event_log.append((evt.frame_id, evt.event_type, evt.track_id, cause_short))
                marker = "▶ EMERGE" if evt.event_type == "emerge" else "✕ GONE"
                cause_tag = f" ({cause_short})" if cause_short else ""
                this_frame_event_strs.append(f"{marker} #{evt.track_id}{cause_tag}")

            # --- Draw boxes ---
            rows = frame_data.get(abs_idx)
            n_tracks    = 0
            n_synthetic = 0

            if rows is not None:
                n_tracks    = len(rows)
                n_synthetic = int(rows["is_synthetic"].sum())

                row_iter = list(rows.itertuples(index=False))
                if identity_active:
                    row_iter = identity_draw_order(row_iter, identity_tracks)
                for row in row_iter:
                    tid    = int(row.track_id)
                    id_info = identity_tracks.get(str(tid))
                    color = identity_box_color(id_info, identity_active, tid)
                    source = getattr(row, "box_source", "original")

                    x1 = max(0, int(row.x1 * scale))
                    y1 = max(0, int(row.y1 * scale))
                    x2 = min(out_w - 1, int(row.x2 * scale))
                    y2 = min(out_h - 1, int(row.y2 * scale))

                    # Flash alpha: ramps from 1.0 → 0.0 over flash_frames
                    remaining = flash_state.get(tid, 0)
                    fa = remaining / flash_frames if remaining > 0 else 0.0

                    # Cause-specific flash color + cause badge from analysis
                    flash_col   = None
                    cause_badge = None
                    if analysis and str(tid) in analysis:
                        a_entry    = analysis[str(tid)]
                        cause_badge = a_entry.get("cause_short")
                        raw_col    = a_entry.get("flash_color_bgr")
                        if raw_col:
                            flash_col = tuple(raw_col)

                    _draw_box(
                        frame,
                        x1, y1, x2, y2,
                        color           = color,
                        track_id        = tid,
                        conf            = float(row.conf),
                        tc              = float(row.track_confidence),
                        source          = source,
                        flash_alpha     = fa,
                        scale           = scale,
                        flash_color     = flash_col,
                        cause_badge     = cause_badge,
                        identity_info   = id_info,
                        identity_active = identity_active,
                    )

            # --- Decay flash counters ---
            for tid in list(flash_state):
                flash_state[tid] -= 1
                if flash_state[tid] <= 0:
                    del flash_state[tid]

            # --- HUD overlays ---
            _draw_main_hud(frame, abs_idx, n_tracks, n_synthetic, this_frame_event_strs, identity_summary=identity_hud)
            _draw_event_log(frame, event_log, analysis=analysis)

            writer.write(frame)
            processed += 1

            if processed % 100 == 0:
                pct = 100.0 * processed / max(1, _end - start_frame)
                print(f"[render]  {processed}/{_end - start_frame} frames ({pct:.1f}%)")
        succeeded = True
    finally:
        cap.release()
        writer.release()
        if succeeded and tmp_path.is_file():
            os.replace(tmp_path, out_file)
        elif tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    print(f"[render] Done. {processed} frames written -> {out_path}")

    # Print event summary table for easy seek reference
    print("\n" + "=" * 55)
    print(f"  {'Frame':>6}  {'Type':<8}  {'Track ID':>8}")
    print("  " + "-" * 51)
    all_events_sorted = sorted(
        (e for evts in id_events.values() for e in evts
         if start_frame <= e.frame_id < _end),
        key=lambda e: e.frame_id,
    )
    for e in all_events_sorted:
        print(f"  {e.frame_id:>6}  {e.event_type:<8}  #{e.track_id:>6}")
    print("=" * 55 + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Render stage_9_final.parquet overlay with ID-event highlights."
    )
    parser.add_argument("--exp-id",       required=True,          help="Experiment ID (e.g. exp_t1000_1088)")
    parser.add_argument("--video",        required=True,          help="Source video path")
    parser.add_argument("--out",          required=True,          help="Output MP4 path")
    parser.add_argument("--codec",        default="mp4v",         help="FourCC codec (default: mp4v)")
    parser.add_argument("--fps",          type=float, default=0.0, help="Override output FPS (0=source)")
    parser.add_argument("--start-frame",  type=int,   default=0,  help="First frame (inclusive)")
    parser.add_argument("--end-frame",    type=int,   default=-1, help="Last frame exclusive (-1=all)")
    parser.add_argument("--scale",        type=float, default=1.0, help="Resize scale (e.g. 0.5 for half)")
    parser.add_argument("--flash-frames", type=int, default=FLASH_FRAMES_DEFAULT,
                        help=f"Frames the highlight persists after an ID event (default: {FLASH_FRAMES_DEFAULT})")
    parser.add_argument("--analysis",    default=None,
                        help="Path to track_split_analysis.json from analyze_track_splits.py")
    args = parser.parse_args()

    render(
        exp_id        = args.exp_id,
        video_path    = args.video,
        out_path      = args.out,
        codec         = args.codec,
        fps_override  = args.fps,
        start_frame   = args.start_frame,
        end_frame     = args.end_frame,
        scale         = args.scale,
        flash_frames  = args.flash_frames,
        analysis_path = args.analysis,
    )

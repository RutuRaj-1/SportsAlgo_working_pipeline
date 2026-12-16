"""Phase 7A completion: canonical identity labels are painted after unresolved/candidate labels.

On Night Trial 4 the label of a PROVISIONAL identity near the top of the frame (P2, trk_0286) was covered on every
genuine frame by unresolved labels drawn later in Stage 9 row order. The renderer now paints identity-bearing boxes
last within a frame. Only the painting order changes: boxes, label text and colours are untouched.
"""
from __future__ import annotations

from collections import namedtuple
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.exp_det_track.render_overlay import (identity_box_color, identity_draw_order, identity_label_lines,
                                              render)

Row = namedtuple("Row", "track_id tag")


def test_identity_draw_order_ranks_and_is_stable():
    tracks = {"1": {"status": "PROVISIONAL"}, "2": {"status": "UNKNOWN"}, "3": {"status": "CANDIDATE"},
              "4": {"status": "AMBIGUOUS"}, "6": {"status": "VERIFIED"}}
    rows = [Row(1, "a"), Row(2, "b"), Row(3, "c"), Row(4, "d"), Row(5, "e"), Row(6, "f"), Row(7, "g")]
    ordered = [r.track_id for r in identity_draw_order(rows, tracks)]
    assert ordered == [2, 5, 7, 3, 1, 4, 6]  # unknown/unmapped, then candidate, then identities, stable within rank
    assert sorted(ordered) == [r.track_id for r in rows]  # nothing added or dropped


def _row(frame, tid, x1, y1, x2, y2):
    return {"frame_id": frame, "track_id": tid, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "conf": 0.9,
            "track_confidence": 0.9, "is_synthetic": False, "box_source": "original"}


def test_provisional_label_is_not_covered_by_a_later_unresolved_label(tmp_path: Path):
    exp_dir = tmp_path / "job"
    exp_dir.mkdir()
    # Both boxes start at the frame top, so both label pills clamp to y=0 at the same x and overlap completely.
    # Track 5 (PROVISIONAL) precedes track 9 (UNKNOWN) in row order: before the fix track 9's pill covered P1's.
    pd.DataFrame([_row(f, t, 900.0, 4.0, 1000.0, 200.0) for f in range(3) for t in (5, 9)]).to_parquet(
        exp_dir / "stage_9_final.parquet", index=False)
    video = tmp_path / "src.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (1280, 720))
    for _ in range(3):
        w.write(np.full((720, 1280, 3), 90, np.uint8))
    w.release()
    info = {"status": "PROVISIONAL", "canonical_identity_id": "cid_test_draw_order", "display_player_number": 1,
            "canonical_identity_state": "PROVISIONAL", "track_id": 5, "tracklet_id": "trk_0005"}
    overlay = {"tracks": {"5": info, "9": {"status": "UNKNOWN", "track_id": 9, "tracklet_id": "trk_0009"}}}
    out = exp_dir / "annotated_overlay.mp4"
    render(exp_id=str(exp_dir), video_path=str(video), out_path=str(out), identity_overlay=overlay)

    cap = cv2.VideoCapture(str(out))
    ok, frame = cap.read()
    cap.release()
    assert ok
    id_text, _ = identity_label_lines(info, 5, 0.9, "original")
    assert id_text == "P1 | UNVERIFIED"
    expected = np.array(identity_box_color(info, True, 5), np.float32) * 0.65  # pill colour after 35% darkening
    unknown = np.array(identity_box_color(overlay["tracks"]["9"], True, 9), np.float32) * 0.65
    # Sample right of the HUD panel, inside both overlapping pills.
    pill = frame[2:20, 904:960].reshape(-1, 3).astype(np.float32)
    measured = np.median(pill, axis=0)
    assert np.linalg.norm(measured - expected) < 30.0, (measured, expected)
    assert np.linalg.norm(measured - unknown) > np.linalg.norm(measured - expected)

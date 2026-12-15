#!/usr/bin/env python
"""Phase 4A — D19 evidence crop-alignment check (READ-ONLY; run on a scratch copy of the store).

Re-cuts every published evidence crop from the SEQUENTIALLY decoded frame (the decode order Stage 1/2b use) with
the production crop geometry and JPEG encoder, compares it with the stored crop SHA-256, and compares stored sample
timestamps with sequential decoder PTS.
Usage: python scripts/probe_bpbreid/p4a_crop_alignment.py <store_root> <match_id> <job_id>
"""
import hashlib, json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, ".")
from src.identity.evidence_contracts import EVIDENCE_MANIFEST, EvidenceManifest
from src.identity import tracklet_crops as tc
root = Path(sys.argv[1]); mid, jid = sys.argv[2], sys.argv[3]
out = root / "matches" / mid / "outputs" / jid
ev = EvidenceManifest.model_validate_json((out / EVIDENCE_MANIFEST).read_bytes())
samples = [s for t in ev.tracklets for s in t.samples]
by_frame = {}
for s in samples: by_frame.setdefault(s.frame_id, []).append(s)
video = str(next((root / "matches" / mid / "input" / "video").glob("original_video.*")))
cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS); i = -1; match = mismatch = 0; diffs = []; tsd = []
seq_pts = {}
while True:
    ok, frame = cap.read(); i += 1
    if not ok: break
    if i not in by_frame: continue
    seq_pts[i] = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
    for s in by_frame[i]:
        x1, y1, x2, y2 = s.bbox
        import math
        l, t, r, b = math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)
        crop = frame[t:b, l:r]
        md = ev.policy.preview_max_dim or 480
        if max(crop.shape[:2]) > md:
            sc = md / max(crop.shape[:2]); crop = cv2.resize(crop, (max(1, round(crop.shape[1] * sc)), max(1, round(crop.shape[0] * sc))), interpolation=cv2.INTER_AREA)
        sha = hashlib.sha256(tc.encode_jpeg(crop, 92)).hexdigest()
        if sha == s.crop_sha256: match += 1
        else:
            mismatch += 1
            stored = cv2.imdecode(np.frombuffer((out / "identity" / s.crop_relative_path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if stored is not None and stored.shape == crop.shape:
                diffs.append(float(np.abs(stored.astype(int) - crop.astype(int)).mean()))
        if s.timestamp_seconds is not None:
            tsd.append(s.timestamp_seconds - seq_pts[i])
cap.release()
tsd = np.array(tsd)
print(json.dumps({"match": mid, "fps": fps, "samples": len(samples), "sha_equal_sequential_frame": match, "sha_differs": mismatch,
                  "mean_abs_pixel_diff_of_differing (0-255)": round(float(np.median(diffs)), 1) if diffs else None,
                  "timestamp_sources": dict(zip(*np.unique([s.timestamp_source for s in samples], return_counts=True))) if samples else {},
                  "stored_ts_minus_sequential_pts_s": {"median": round(float(np.median(tsd)), 3), "min": round(float(tsd.min()), 3), "max": round(float(tsd.max()), 3)} if len(tsd) else None}, default=str))

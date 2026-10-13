import pandas as pd
import numpy as np
import cv2
import base64
from pathlib import Path
from tqdm import tqdm
import random

base_dir = Path("d:/SportsAlgo/workspace/football_vision")
# We use Stage 5 tracks here, which are the fragmented tracklets BEFORE they get stitched
# This lets the user see what tracks *should* be merged and what the ReID model thinks.
stage5_path = base_dir / "data/experiments/run_swin6_appearance_ON/pipeline/stage_5_tracks_merged.parquet"
emb_path = base_dir / "data/experiments/run_swin6_appearance_ON/pipeline/stage_2b_embeddings.parquet"
video_path = base_dir / "data/test/test_1.mp4"
output_html = base_dir / "docs/data/changes/2026-07-11_session30_track_explorer.html"

def get_base64_crop(frame, bbox):
    x1, y1, x2, y2 = map(int, bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return ""
    h, w = crop.shape[:2]
    if h > 100:
        scale = 100 / h
        crop = cv2.resize(crop, (int(w * scale), 100))
    _, buffer = cv2.imencode('.jpg', crop)
    return base64.b64encode(buffer).decode('utf-8')

def masked_cosine(emb1, vis1, emb2, vis2):
    v_joint = vis1 * vis2
    v_sum = np.sum(v_joint)
    if v_sum == 0:
        return 0.0
    # L2 normalize embeddings per part (axis 1)
    e1_norm = emb1 / (np.linalg.norm(emb1, axis=1, keepdims=True) + 1e-8)
    e2_norm = emb2 / (np.linalg.norm(emb2, axis=1, keepdims=True) + 1e-8)
    sims = np.sum(e1_norm * e2_norm, axis=1)
    return float(np.sum(sims * v_joint) / v_sum)

def aggregate_track_embeddings(embs):
    """Aggregate a list of (embedding, visibility) tuples into a single (mean_emb, mean_vis) tuple."""
    if not embs:
        return None
    # We simply take the mean of embeddings and mean of visibilities
    e_stack = np.stack([e for e, v in embs])
    v_stack = np.stack([v for e, v in embs])
    
    # We could weight by visibility, but simple mean is standard for the aggregate
    mean_e = np.mean(e_stack, axis=0)
    mean_v = np.mean(v_stack, axis=0)
    return (mean_e, mean_v)

def main():
    print("Loading parquets...")
    df5 = pd.read_parquet(stage5_path)
    df_emb = pd.read_parquet(emb_path)
    
    # Filter to valid embeddings only
    df_emb = df_emb[df_emb['embed_valid'] == True]
    
    emb_dict = {}
    for row in df_emb.itertuples():
        v = np.array(row.part_visibility, dtype=np.float32)
        e = np.array(row.embedding, dtype=np.float32).reshape(len(v), -1)
        emb_dict[(int(row.frame_id), int(row.det_idx))] = (e, v)
        
    print("Finding representative frames for each Stage-5 tracklet...")
    # Get original boxes only
    df_orig = df5[df5['box_source'] == 'original'].copy()
    
    tracks_info = {}
    frames_needed = set()
    
    for trk_id, group in df_orig.groupby('track_id'):
        group = group.sort_values('frame_id')
        rows = list(group.itertuples())
        
        # Select up to 10 evenly spaced frames
        if len(rows) <= 10:
            selected = rows
        else:
            indices = np.linspace(0, len(rows)-1, 10, dtype=int)
            selected = [rows[i] for i in indices]
            
        tracks_info[trk_id] = {
            'rows': selected,
            'start_frame': int(group['frame_id'].min()),
            'end_frame': int(group['frame_id'].max()),
            'all_rows': rows
        }
        for r in selected:
            frames_needed.add(int(r.frame_id))
            
    print(f"Extracting frames from video (need {len(frames_needed)} frames)...")
    cap = cv2.VideoCapture(str(video_path))
    frame_cache = {}
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx in frames_needed:
            frame_cache[frame_idx] = frame.copy()
        frame_idx += 1
    cap.release()
    
    print("Aggregating embeddings per tracklet...")
    track_embs = {}
    for trk_id, info in tracks_info.items():
        all_embs = []
        for r in info['all_rows']:
            # Depending on column name 'src_det_idx' or 'det_idx'
            det_col = r.src_det_idx if hasattr(r, 'src_det_idx') else r.det_idx
            k = (int(r.frame_id), int(det_col))
            if k in emb_dict:
                all_embs.append(emb_dict[k])
        
        agg = aggregate_track_embeddings(all_embs)
        if agg is not None:
            track_embs[trk_id] = agg
            
    print("Computing track-to-track similarities...")
    # For each track A, find the top 5 most similar tracks
    top_matches = {}
    valid_tids = list(track_embs.keys())
    
    for tA in tqdm(valid_tids, desc="Comparing"):
        eA, vA = track_embs[tA]
        matches = []
        for tB in valid_tids:
            if tA == tB:
                continue
            eB, vB = track_embs[tB]
            sim = masked_cosine(eA, vA, eB, vB)
            
            # Check temporal gap
            startA, endA = tracks_info[tA]['start_frame'], tracks_info[tA]['end_frame']
            startB, endB = tracks_info[tB]['start_frame'], tracks_info[tB]['end_frame']
            
            # temporal distance: gap if disjoint, 0 if overlap
            if endA < startB: gap = startB - endA
            elif endB < startA: gap = startA - endB
            else: gap = 0 # overlap
            
            is_valid_gap = gap > 0 and gap <= 60 # AFLINK_MAX_GAP_FRAMES = 60 usually
            
            matches.append({
                'track': tB, 
                'sim': sim, 
                'gap': gap,
                'overlap': gap == 0,
                'valid_gap': is_valid_gap
            })
            
        matches.sort(key=lambda x: x['sim'], reverse=True)
        top_matches[tA] = matches[:5]
        
    print("Generating HTML...")
    html = [
        "<html><head><style>",
        "body { font-family: sans-serif; background: #111; color: #eee; margin: 20px; }",
        ".track-container { border: 2px solid #555; border-radius: 8px; margin-bottom: 20px; padding: 15px; background: #1a1a1a; }",
        ".track-header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #444; padding-bottom: 10px; margin-bottom: 10px; }",
        ".track-header h2 { margin: 0; color: #60a5fa; }",
        ".crops-list { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 15px; }",
        ".crop-item { text-align: center; }",
        ".crop-item img { border: 1px solid #777; border-radius: 4px; max-height: 100px; }",
        ".matches-container { background: #222; border-radius: 6px; padding: 10px; }",
        ".matches-container h3 { margin-top: 0; color: #ddd; font-size: 1.1em; }",
        ".match-row { display: flex; align-items: center; gap: 15px; margin-bottom: 10px; padding-bottom: 10px; border-bottom: 1px solid #333; }",
        ".match-info { min-width: 200px; }",
        ".match-info strong { color: #facc15; font-size: 1.1em; }",
        ".valid-link { color: #4ade80; }",
        ".invalid-link { color: #f87171; }",
        ".overlap-link { color: #a78bfa; }",
        "</style></head><body>",
        "<h1>Stage 5 Tracklet Explorer & Matcher</h1>",
        "<p>This tool displays 10 evenly spaced crops for every fragmented tracklet (Stage 5) and scores them against ALL other tracklets using their aggregated appearance embeddings. Use this to audit which tracklets <i>should</i> be stitched and what the ReID model's top 5 guesses are.</p>"
    ]
    
    # Sort tracks by ID
    for trk_id in sorted(valid_tids):
        info = tracks_info[trk_id]
        
        html.append(f"<div class='track-container'>")
        html.append(f"<div class='track-header'>")
        html.append(f"<h2>Tracklet {trk_id}</h2>")
        html.append(f"<div>Frames: {info['start_frame']} &rarr; {info['end_frame']} (Span: {info['end_frame'] - info['start_frame']}f)</div>")
        html.append(f"</div>")
        
        html.append("<div class='crops-list'>")
        for r in info['rows']:
            f_id = int(r.frame_id)
            if f_id in frame_cache:
                bbox = [r.x1, r.y1, r.x2, r.y2]
                b64 = get_base64_crop(frame_cache[f_id], bbox)
                if b64:
                    html.append(f"<div class='crop-item'><img src='data:image/jpeg;base64,{b64}'><br><small>F:{f_id}</small></div>")
        html.append("</div>")
        
        html.append("<div class='matches-container'>")
        html.append("<h3>Top 5 Appearance Matches:</h3>")
        
        for match in top_matches.get(trk_id, []):
            m_trk = match['track']
            m_sim = match['sim']
            
            # Determine status label
            if match['overlap']:
                status = f"<span class='overlap-link'>Overlap (Co-present)</span>"
            elif match['valid_gap']:
                status = f"<span class='valid-link'>Valid Gap ({match['gap']}f)</span>"
            else:
                status = f"<span class='invalid-link'>Huge Gap ({match['gap']}f)</span>"
                
            html.append("<div class='match-row'>")
            html.append(f"<div class='match-info'>Match: <b>Track {m_trk}</b><br>Sim: <strong>{m_sim:.4f}</strong><br>{status}</div>")
            
            html.append("<div class='crops-list' style='margin-bottom:0;'>")
            # Show up to 5 crops of the matched track
            m_info = tracks_info[m_trk]
            for r in m_info['rows'][:5]:
                f_id = int(r.frame_id)
                if f_id in frame_cache:
                    bbox = [r.x1, r.y1, r.x2, r.y2]
                    b64 = get_base64_crop(frame_cache[f_id], bbox)
                    if b64:
                        html.append(f"<div class='crop-item'><img src='data:image/jpeg;base64,{b64}'><br><small>F:{f_id}</small></div>")
            html.append("</div>")
            html.append("</div>") # match-row
            
        html.append("</div>") # matches-container
        html.append("</div>") # track-container
        
    html.append("</body></html>")
    
    with open(output_html, "w", encoding="utf-8") as f:
        f.write("\n".join(html))
        
    print(f"Done! Written to {output_html}")

if __name__ == "__main__":
    main()

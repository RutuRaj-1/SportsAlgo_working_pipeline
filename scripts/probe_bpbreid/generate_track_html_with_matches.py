import pandas as pd
import numpy as np
import cv2
import base64
from pathlib import Path
from collections import defaultdict

base_dir = Path("d:/SportsAlgo/workspace/football_vision")
stage9_path = base_dir / "data/experiments/run_swin6_appearance_ON/pipeline/stage_9_final.parquet"
emb_path = base_dir / "data/experiments/run_swin6_appearance_ON/pipeline/stage_2b_embeddings.parquet"
video_path = base_dir / "data/test/test_1.mp4"
output_html = base_dir / "docs/data/changes/2026-07-11_session30_track_evaluation_with_matches.html"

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

def calc_cross_sim(embs_A, embs_B):
    if not embs_A or not embs_B:
        return 0.0
    sims = []
    for e1, v1 in embs_A:
        for e2, v2 in embs_B:
            sims.append(masked_cosine(e1, v1, e2, v2))
    return np.mean(sims)

def main():
    print("Loading parquets...")
    df9 = pd.read_parquet(stage9_path)
    df_emb = pd.read_parquet(emb_path)
    
    df_emb = df_emb[df_emb['embed_valid'] == True]
    
    emb_dict = {}
    for row in df_emb.itertuples():
        v = np.array(row.part_visibility, dtype=np.float32)
        e = np.array(row.embedding, dtype=np.float32).reshape(len(v), -1)
        emb_dict[(int(row.frame_id), int(row.det_idx))] = (e, v)
        
    print("Finding track starts and ends...")
    df_orig = df9[df9['box_source'] == 'original'].copy()
    df_orig = df_orig.sort_values(['track_id', 'frame_id'])
    
    tracks_info = {}
    frames_needed = set()
    
    for trk_id, group in df_orig.groupby('track_id'):
        start_rows = group.head(5)
        end_rows = group.tail(5)
        
        info = {'start': [], 'end': []}
        
        for _, r in start_rows.iterrows():
            frames_needed.add(int(r.frame_id))
            info['start'].append(r)
            
        for _, r in end_rows.iterrows():
            frames_needed.add(int(r.frame_id))
            info['end'].append(r)
            
        tracks_info[trk_id] = info
        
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
    
    # Pre-extract embeddings for each track's start and end
    print("Preparing embeddings...")
    track_embs = {}
    for trk_id, info in tracks_info.items():
        start_embs = []
        end_embs = []
        for r in info['start']:
            k = (int(r.frame_id), int(r.src_det_idx))
            if k in emb_dict:
                start_embs.append(emb_dict[k])
        for r in info['end']:
            k = (int(r.frame_id), int(r.src_det_idx))
            if k in emb_dict:
                end_embs.append(emb_dict[k])
        track_embs[trk_id] = {'start': start_embs, 'end': end_embs}

    print("Computing cross-track similarities...")
    # For each track A, find the most similar track B (comparing A's end to B's start)
    top_matches = {}
    for trk_a in tracks_info.keys():
        embs_A_end = track_embs[trk_a]['end']
        last_frame_A = tracks_info[trk_a]['end'][-1].frame_id if tracks_info[trk_a]['end'] else 0
        
        matches = []
        for trk_b in tracks_info.keys():
            if trk_a == trk_b:
                continue
            first_frame_B = tracks_info[trk_b]['start'][0].frame_id if tracks_info[trk_b]['start'] else 0
            
            # We compute similarity even if B is before A chronologically to see global embedding confusion,
            # but we annotate if it's temporally valid (B after A)
            time_valid = (first_frame_B > last_frame_A)
            
            embs_B_start = track_embs[trk_b]['start']
            sim = calc_cross_sim(embs_A_end, embs_B_start)
            
            if sim > 0:
                matches.append((sim, trk_b, time_valid, first_frame_B - last_frame_A))
                
        # Sort by similarity descending
        matches.sort(key=lambda x: x[0], reverse=True)
        top_matches[trk_a] = matches[:3] # Keep top 3

    print("Generating HTML...")
    html = [
        "<html><head><style>",
        "body { font-family: sans-serif; background: #111; color: #eee; }",
        ".track { border: 1px solid #444; margin: 10px; padding: 10px; background: #222; }",
        ".row { display: flex; gap: 20px; margin-top: 10px; }",
        ".group { border: 1px dashed #555; padding: 5px; flex: 1; }",
        ".crops { display: flex; gap: 5px; flex-wrap: wrap; }",
        "img { border: 1px solid #777; max-height: 100px; }",
        ".metric { font-size: 1.1em; color: #4ade80; font-weight: bold; margin-bottom: 10px; }",
        ".match-card { border: 1px solid #666; padding: 5px; background: #333; margin-top: 5px; }",
        ".match-title { font-size: 0.9em; font-weight: bold; color: #60a5fa; }",
        ".match-valid { color: #4ade80; }",
        ".match-invalid { color: #f87171; }",
        "</style></head><body>",
        "<h1>Track Start/End Evaluation + Top Matches (86 tracks)</h1>",
        "<p>Shows start/end crops and the top 3 most similar tracks based on appearance (End of this track vs Start of other tracks).</p>"
    ]
    
    for trk_id, info in tracks_info.items():
        self_sim = calc_cross_sim(track_embs[trk_id]['start'], track_embs[trk_id]['end'])
        frames_span = info['end'][-1].frame_id - info['start'][0].frame_id if info['end'] and info['start'] else 0
        
        html.append(f"<div class='track'>")
        html.append(f"<h2>Track {trk_id}</h2>")
        html.append(f"<div class='metric'>Self Start-to-End Similarity: {self_sim:.4f} | Frame Span: {frames_span}</div>")
        
        html.append("<div class='row'>")
        
        # Start crops
        html.append("<div class='group'><h3>Start Crops</h3><div class='crops'>")
        for r in info['start']:
            f_id = int(r.frame_id)
            if f_id in frame_cache:
                bbox = [r.x1, r.y1, r.x2, r.y2]
                b64 = get_base64_crop(frame_cache[f_id], bbox)
                if b64:
                    html.append(f"<div><img src='data:image/jpeg;base64,{b64}'><br><small>F:{f_id}</small></div>")
        html.append("</div></div>")
        
        # End crops
        html.append("<div class='group'><h3>End Crops</h3><div class='crops'>")
        for r in info['end']:
            f_id = int(r.frame_id)
            if f_id in frame_cache:
                bbox = [r.x1, r.y1, r.x2, r.y2]
                b64 = get_base64_crop(frame_cache[f_id], bbox)
                if b64:
                    html.append(f"<div><img src='data:image/jpeg;base64,{b64}'><br><small>F:{f_id}</small></div>")
        html.append("</div></div>")
        
        # Top matches
        html.append("<div class='group'><h3>Top Matches (Appearance Only)</h3>")
        html.append("<div style='font-size: 0.8em; color: #aaa; margin-bottom: 5px;'>Comparing this track's END vs other tracks' START</div>")
        html.append("<div class='crops'>")
        
        for sim, match_trk, time_valid, gap in top_matches.get(trk_id, []):
            time_lbl = f"<span class='match-valid'>Valid (gap: {gap}f)</span>" if time_valid else f"<span class='match-invalid'>Past (gap: {gap}f)</span>"
            html.append(f"<div class='match-card'>")
            html.append(f"<div class='match-title'>Track {match_trk} | Sim: {sim:.4f}</div>")
            html.append(f"<div style='font-size: 0.8em;'>{time_lbl}</div>")
            
            # Show the first start crop of the matched track
            match_start_r = tracks_info[match_trk]['start'][0] if tracks_info[match_trk]['start'] else None
            if match_start_r is not None:
                f_id = int(match_start_r.frame_id)
                if f_id in frame_cache:
                    bbox = [match_start_r.x1, match_start_r.y1, match_start_r.x2, match_start_r.y2]
                    b64 = get_base64_crop(frame_cache[f_id], bbox)
                    if b64:
                        html.append(f"<img src='data:image/jpeg;base64,{b64}' style='margin-top: 5px;'>")
            html.append("</div>")
            
        html.append("</div></div>") # end crops & group
        
        html.append("</div></div>") # end row & track
        
    html.append("</body></html>")
    
    with open(output_html, "w", encoding="utf-8") as f:
        f.write("\n".join(html))
        
    print(f"Done! Written to {output_html}")

if __name__ == "__main__":
    main()

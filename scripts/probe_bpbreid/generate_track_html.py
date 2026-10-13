import pandas as pd
import numpy as np
import cv2
import base64
from pathlib import Path
from tqdm import tqdm

base_dir = Path("d:/SportsAlgo/workspace/football_vision")
stage9_path = base_dir / "data/experiments/run_swin6_appearance_ON/pipeline/stage_9_final.parquet"
emb_path = base_dir / "data/experiments/run_swin6_appearance_ON/pipeline/stage_2b_embeddings.parquet"
video_path = base_dir / "data/test/test_1.mp4"
output_html = base_dir / "docs/data/changes/2026-07-11_session30_track_evaluation.html"

def get_base64_crop(frame, bbox):
    x1, y1, x2, y2 = map(int, bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return ""
    # Resize for display
    h, w = crop.shape[:2]
    if h > 100:
        scale = 100 / h
        crop = cv2.resize(crop, (int(w * scale), 100))
    _, buffer = cv2.imencode('.jpg', crop)
    return base64.b64encode(buffer).decode('utf-8')

def masked_cosine(emb1, vis1, emb2, vis2):
    # emb: (K, D), vis: (K,)
    v_joint = vis1 * vis2
    v_sum = np.sum(v_joint)
    if v_sum == 0:
        return 0.0
    sims = np.sum(emb1 * emb2, axis=1) # (K,)
    return np.sum(sims * v_joint) / v_sum

def main():
    print("Loading parquets...")
    df9 = pd.read_parquet(stage9_path)
    df_emb = pd.read_parquet(emb_path)
    
    # Filter to valid embeddings
    df_emb = df_emb[df_emb['embed_valid'] == True]
    
    # Create embedding dict
    emb_dict = {}
    for row in df_emb.itertuples():
        v = np.array(row.part_visibility, dtype=np.float32)
        e = np.array(row.embedding, dtype=np.float32).reshape(len(v), -1)
        emb_dict[(int(row.frame_id), int(row.det_idx))] = (e, v)
        
    print("Finding track starts and ends...")
    # Get original boxes only to ensure we have good crops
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
    
    print("Generating HTML...")
    html = [
        "<html><head><style>",
        "body { font-family: sans-serif; background: #111; color: #eee; }",
        ".track { border: 1px solid #444; margin: 10px; padding: 10px; background: #222; }",
        ".row { display: flex; gap: 20px; margin-top: 10px; }",
        ".group { border: 1px dashed #555; padding: 5px; flex: 1; }",
        ".crops { display: flex; gap: 5px; flex-wrap: wrap; }",
        "img { border: 1px solid #777; max-height: 100px; }",
        ".metric { font-size: 1.2em; color: #4ade80; font-weight: bold; margin-bottom: 10px; }",
        "</style></head><body>",
        "<h1>Track Start/End Evaluation (86 tracks)</h1>"
    ]
    
    for trk_id, info in tracks_info.items():
        # Get start/end embeddings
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
                
        # Calculate cross-similarity between start and end
        sim_val = 0.0
        if start_embs and end_embs:
            sims = []
            for e1, v1 in start_embs:
                for e2, v2 in end_embs:
                    sims.append(masked_cosine(e1, v1, e2, v2))
            sim_val = np.mean(sims)
            
        html.append(f"<div class='track'>")
        html.append(f"<h2>Track {trk_id}</h2>")
        
        frames_span = info['end'][-1].frame_id - info['start'][0].frame_id if info['end'] and info['start'] else 0
        html.append(f"<div class='metric'>Start-to-End Similarity (masked_mean_cosine): {sim_val:.4f} | Frame Span: {frames_span}</div>")
        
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
        
        html.append("</div></div>")
        
    html.append("</body></html>")
    
    with open(output_html, "w", encoding="utf-8") as f:
        f.write("\n".join(html))
        
    print(f"Done! Written to {output_html}")

if __name__ == "__main__":
    main()

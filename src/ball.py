# src/ball.py
import os
import json
import cv2
from ultralytics import YOLO
from pathlib import Path

from src.config import (
    VIDEO_PATH,
    IMG_SIZE,
    FPS_OVERRIDE,
    BALL_MODEL_PATH,
    BALL_CONF,
    BALL_IOU,
    BALL_CLASS_ID,
    SAVE_BALL_DEBUG_FRAMES,
    BALL_DEBUG_DIR,
    BALL_DEBUG_SAVE_EVERY_N_FRAMES,
    SAVE_BALL_JSONL,
    BALL_JSONL_PATH,
    BALL_SHOW_WINDOW,
    BALL_WINDOW_NAME,
)

def get_video_fps(video_path: str) -> float:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if fps is None or fps <= 0:
        return 25.0
    return float(fps)

def pick_best_box(boxes):
    if boxes is None or len(boxes) == 0:
        return None
    return max(boxes, key=lambda b: float(b.conf))

def run_ball_detection():
    if SAVE_BALL_DEBUG_FRAMES:
        Path(BALL_DEBUG_DIR).mkdir(parents=True, exist_ok=True)
    if SAVE_BALL_JSONL:
        Path(BALL_JSONL_PATH).parent.mkdir(parents=True, exist_ok=True)

    if not os.path.exists(BALL_MODEL_PATH):
        raise FileNotFoundError(
            f"BALL_MODEL_PATH not found: {BALL_MODEL_PATH}\n"
            f"Update BALL_MODEL_PATH in src/config.py"
        )
    model = YOLO(BALL_MODEL_PATH)

    cap = cv2.VideoCapture(VIDEO_PATH)
    assert cap.isOpened(), f"Video not opening: {VIDEO_PATH}"

    fps = float(FPS_OVERRIDE) if FPS_OVERRIDE else get_video_fps(VIDEO_PATH)
    print(f"[INFO] Using FPS = {fps}")

    show_window = BALL_SHOW_WINDOW
    out_f = open(BALL_JSONL_PATH, "w", encoding="utf-8") if SAVE_BALL_JSONL else None

    frame_idx = 0
    total_frames = 0
    detected_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        total_frames += 1

        predict_kwargs = dict(
            conf=BALL_CONF,
            iou=BALL_IOU,
            imgsz=IMG_SIZE,
            verbose=False,
        )
        if BALL_CLASS_ID is not None:
            predict_kwargs["classes"] = [BALL_CLASS_ID]

        results = model.predict(frame, **predict_kwargs)
        boxes = results[0].boxes
        best = pick_best_box(boxes)

        if best is not None:
            x1, y1, x2, y2 = best.xyxy[0].tolist()
            conf = float(best.conf.item())
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            detected_frames += 1

            rec = {
                "frame_id": int(frame_idx),
                "timestamp_s": float(frame_idx / fps),
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
                "cx": float(cx),
                "cy": float(cy),
                "conf": float(conf),
            }

            if out_f:
                out_f.write(json.dumps(rec) + "\n")

        annotated = results[0].plot()

        if SAVE_BALL_DEBUG_FRAMES and frame_idx % BALL_DEBUG_SAVE_EVERY_N_FRAMES == 0:
            out_path = os.path.join(BALL_DEBUG_DIR, f"frame_{frame_idx:06d}.jpg")
            cv2.imwrite(out_path, annotated)

        if show_window:
            try:
                cv2.imshow(BALL_WINDOW_NAME, annotated)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
            except cv2.error as e:
                print("[WARN] cv2.imshow failed; disabling BALL_SHOW_WINDOW.")
                print(e)
                show_window = False

        frame_idx += 1

    cap.release()
    if out_f:
        out_f.close()

    # Safe on headless servers
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass

    det_rate = detected_frames / max(total_frames, 1)
    print(f"[RESULT] Total frames: {total_frames}")
    print(f"[RESULT] Frames with ball detected: {detected_frames}")
    print(f"[RESULT] Detection rate: {det_rate:.2%}")
    if SAVE_BALL_DEBUG_FRAMES:
        print(f"[RESULT] Debug frames: {BALL_DEBUG_DIR}")
    if SAVE_BALL_JSONL:
        print(f"[RESULT] JSONL output: {BALL_JSONL_PATH}")

if __name__ == "__main__":
    run_ball_detection()

# # src/ball.py
# import os
# import json
# import cv2
# from ultralytics import YOLO

# from src.config import (
#     VIDEO_PATH,
#     IMG_SIZE,
#     FPS_OVERRIDE,
#     BALL_MODEL_PATH,
#     BALL_CONF,
#     BALL_IOU,
#     BALL_CLASS_ID,
#     SAVE_BALL_DEBUG_FRAMES,
#     BALL_DEBUG_DIR,
#     BALL_DEBUG_SAVE_EVERY_N_FRAMES,
#     SAVE_BALL_JSONL,
#     BALL_JSONL_PATH,
#     BALL_SHOW_WINDOW,
#     BALL_WINDOW_NAME,
# )

# def get_video_fps(video_path: str) -> float:
#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         raise RuntimeError(f"Could not open video: {video_path}")
#     fps = cap.get(cv2.CAP_PROP_FPS)
#     cap.release()
#     if fps is None or fps <= 0:
#         return 25.0
#     return float(fps)

# def pick_best_box(boxes):
#     """Pick highest-confidence detection from Ultralytics Boxes."""
#     if boxes is None or len(boxes) == 0:
#         return None
#     return max(boxes, key=lambda b: float(b.conf))

# def run_ball_detection():
#     # Output dirs
#     if SAVE_BALL_DEBUG_FRAMES:
#         os.makedirs(BALL_DEBUG_DIR, exist_ok=True)
#     if SAVE_BALL_JSONL:
#         os.makedirs(os.path.dirname(BALL_JSONL_PATH), exist_ok=True)

#     # Model
#     if not os.path.exists(BALL_MODEL_PATH):
#         raise FileNotFoundError(
#             f"BALL_MODEL_PATH not found: {BALL_MODEL_PATH}\n"
#             f"Update BALL_MODEL_PATH in src/config.py"
#         )
#     model = YOLO(BALL_MODEL_PATH)

#     # Video
#     cap = cv2.VideoCapture(VIDEO_PATH)
#     assert cap.isOpened(), f"Video not opening: {VIDEO_PATH}"

#     fps = float(FPS_OVERRIDE) if FPS_OVERRIDE else get_video_fps(VIDEO_PATH)
#     print(f"[INFO] Using FPS = {fps}")

#     # Local copy to avoid scope issues
#     show_window = BALL_SHOW_WINDOW

#     out_f = open(BALL_JSONL_PATH, "w") if SAVE_BALL_JSONL else None

#     frame_idx = 0
#     total_frames = 0
#     detected_frames = 0

#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break

#         total_frames += 1

#         # Predict
#         # If BALL_CLASS_ID is None (custom 1-class model), don't filter classes.
#         # If BALL_CLASS_ID is set (e.g., 32 for COCO sports ball), filter.
#         predict_kwargs = dict(
#             conf=BALL_CONF,
#             iou=BALL_IOU,
#             imgsz=IMG_SIZE,
#             verbose=False,
#         )
#         if BALL_CLASS_ID is not None:
#             predict_kwargs["classes"] = [BALL_CLASS_ID]

#         results = model.predict(frame, **predict_kwargs)

#         boxes = results[0].boxes
#         best = pick_best_box(boxes)

#         # Record best detection (assume one ball)
#         if best is not None:
#             x1, y1, x2, y2 = best.xyxy[0].tolist()
#             conf = float(best.conf.item())
#             cx = (x1 + x2) / 2.0
#             cy = (y1 + y2) / 2.0

#             detected_frames += 1

#             rec = {
#                 "frame_id": int(frame_idx),
#                 "timestamp_s": float(frame_idx / fps),
#                 "x1": float(x1),
#                 "y1": float(y1),
#                 "x2": float(x2),
#                 "y2": float(y2),
#                 "cx": float(cx),
#                 "cy": float(cy),
#                 "conf": float(conf),
#             }

#             if out_f:
#                 out_f.write(json.dumps(rec) + "\n")

#         # Annotated frame (draws boxes + labels)
#         annotated = results[0].plot()

#         # Debug frame dump
#         if SAVE_BALL_DEBUG_FRAMES and frame_idx % BALL_DEBUG_SAVE_EVERY_N_FRAMES == 0:
#             out_path = os.path.join(BALL_DEBUG_DIR, f"frame_{frame_idx:06d}.jpg")
#             cv2.imwrite(out_path, annotated)

#         # Optional display
#         if show_window:
#             try:
#                 cv2.imshow(BALL_WINDOW_NAME, annotated)
#                 if cv2.waitKey(1) & 0xFF == 27:
#                     break
#             except cv2.error as e:
#                 print("[WARN] cv2.imshow failed; disabling BALL_SHOW_WINDOW.")
#                 print(e)
#                 show_window = False

#         frame_idx += 1

#     cap.release()
#     if out_f:
#         out_f.close()
#     cv2.destroyAllWindows()

#     det_rate = detected_frames / max(total_frames, 1)
#     print(f"[RESULT] Total frames: {total_frames}")
#     print(f"[RESULT] Frames with ball detected: {detected_frames}")
#     print(f"[RESULT] Detection rate: {det_rate:.2%}")
#     if SAVE_BALL_DEBUG_FRAMES:
#         print(f"[RESULT] Debug frames: {BALL_DEBUG_DIR}")
#     if SAVE_BALL_JSONL:
#         print(f"[RESULT] JSONL output: {BALL_JSONL_PATH}")

# if __name__ == "__main__":
#     run_ball_detection()

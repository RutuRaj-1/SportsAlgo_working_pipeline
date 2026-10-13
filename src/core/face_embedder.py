# src/face_embedder.py
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from insightface.app import FaceAnalysis


@dataclass
class FaceEmbeddingResult:
    embedding: np.ndarray          # (512,)
    det_score: float
    blur_score: float
    bbox: Tuple[int, int, int, int]  # x1,y1,x2,y2 (in input image coords)
    yaw: float = 0.0              # head yaw in degrees; 0 = frontal
    pitch: float = 0.0            # head pitch in degrees; 0 = level


class InsightFaceEmbedder:

    def __init__(
        self,
        model_name: str = "buffalo_l",
        ctx_id: int = -1,                 # -1 CPU, 0 GPU (if available)
        det_size: Tuple[int, int] = (640, 640),
        min_det_score: float = 0.55,
        min_face_size: int = 50,          # px
        min_blur_score: float = 40.0,     # Laplacian variance; tune
        allowed_modules: Optional[List[str]] = None,
    ):
        modules = allowed_modules if allowed_modules is not None else ["detection", "recognition"]
        self.app = FaceAnalysis(name=model_name, allowed_modules=modules)
        self.app.prepare(ctx_id=ctx_id, det_size=det_size)

        self.min_det_score = float(min_det_score)
        self.min_face_size = int(min_face_size)
        self.min_blur_score = float(min_blur_score)
        self._rec_model = self._find_rec_model()

    def _find_rec_model(self):
        for model in self.app.models.values():
            if hasattr(model, "get_feat"):
                return model
        return None

    @staticmethod
    def _blur_score(bgr: np.ndarray) -> float:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    @staticmethod
    def _cosine_normalize(x: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(x)
        if n <= 1e-12:
            return x
        return x / n

    def extract_best_face(self, bgr: np.ndarray) -> Optional[FaceEmbeddingResult]:
        faces = self.app.get(bgr)
        if not faces:
            return None

        faces = sorted(faces, key=lambda f: float(getattr(f, "det_score", 0.0)), reverse=True)
        f = faces[0]

        det_score = float(getattr(f, "det_score", 0.0))
        bbox = f.bbox.astype(int).tolist()
        x1, y1, x2, y2 = bbox
        w = max(0, x2 - x1)
        h = max(0, y2 - y1)

        H, W = bgr.shape[:2]
        x1c, y1c = max(0, x1), max(0, y1)
        x2c, y2c = min(W, x2), min(H, y2)
        face_crop = bgr[y1c:y2c, x1c:x2c]
        if face_crop.size == 0:
            return None

        blur = self._blur_score(face_crop)

        if det_score < self.min_det_score:
            return None
        if min(w, h) < self.min_face_size:
            return None
        if blur < self.min_blur_score:
            return None

        emb = f.normed_embedding if hasattr(f, "normed_embedding") else f.embedding
        emb = np.asarray(emb, dtype=np.float32).reshape(-1)
        emb = self._cosine_normalize(emb)

        if not (hasattr(f, "pose") and f.pose is not None):
            return None
        yaw = float(f.pose[1])
        pitch = float(f.pose[0])

        return FaceEmbeddingResult(
            embedding=emb,
            det_score=det_score,
            blur_score=blur,
            bbox=(int(x1), int(y1), int(x2), int(y2)),
            yaw=yaw,
            pitch=pitch,
        )

    def embed_aligned(self, aligned_112: np.ndarray) -> Optional[np.ndarray]:
        batch = self.embed_aligned_batch([aligned_112])
        return batch[0] if batch else None

    def embed_aligned_batch(self, aligned_crops: Sequence[np.ndarray]) -> List[Optional[np.ndarray]]:
        if not aligned_crops:
            return []

        if self._rec_model is not None:
            try:
                feats = self._rec_model.get_feat(list(aligned_crops))
                out: List[Optional[np.ndarray]] = []
                for i in range(len(aligned_crops)):
                    emb = np.asarray(feats[i], dtype=np.float32).reshape(-1)
                    out.append(self._cosine_normalize(emb))
                return out
            except Exception:
                pass

        return [self._embed_aligned_fallback(c) for c in aligned_crops]

    def _embed_aligned_fallback(self, aligned_112: np.ndarray) -> Optional[np.ndarray]:
        result = self.extract_best_face(aligned_112)
        return result.embedding if result is not None else None


class AdaFaceEmbedder:

    def __init__(
        self,
        ctx_id: int = 0,
        det_size: Tuple[int, int] = (640, 640),
        min_det_score: float = 0.35,
        min_face_size: int = 30,
        min_blur_score: float = 10.0,
        ckpt_path: str = "",
        arch: str = "ir_50",
        adaface_dir: str = "/workspace/adaface",
    ):
        import torch

        self.det_app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"])
        self.det_app.prepare(ctx_id=ctx_id, det_size=det_size)

        self.device = "cuda" if ctx_id >= 0 else "cpu"
        self._torch = torch

        self.rec_model = self._load_model(arch, ckpt_path, adaface_dir)
        self.rec_model.eval()
        self.rec_model = self.rec_model.to(self.device)

        self.min_det_score = float(min_det_score)
        self.min_face_size = int(min_face_size)
        self.min_blur_score = float(min_blur_score)

        print(f"[INFO] AdaFaceEmbedder ready (arch={arch}, device={self.device})")

    def _load_model(self, arch: str, ckpt_path: str, adaface_dir: str):
        import torch

        if not os.path.isdir(adaface_dir):
            raise RuntimeError(
                f"AdaFace repo not found at {adaface_dir}. "
                f"Run: git clone https://github.com/mk-minchul/AdaFace {adaface_dir}"
            )

        if adaface_dir not in sys.path:
            sys.path.insert(0, adaface_dir)

        import net
        model = net.build_model(arch)

        if ckpt_path and os.path.exists(ckpt_path):
            state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            sd = state.get("state_dict", state)
            sd = {k.replace("net.", "").replace("model.", "").replace("module.", ""): v for k, v in sd.items()}
            model.load_state_dict(sd, strict=False)
            print(f"[INFO] Loaded AdaFace weights → {ckpt_path}")

        return model

    def extract_best_face(self, bgr: np.ndarray) -> Optional[FaceEmbeddingResult]:
        from insightface.utils.face_align import norm_crop

        faces = self.det_app.get(bgr)
        if not faces:
            return None

        faces = sorted(faces, key=lambda f: float(getattr(f, "det_score", 0.0)), reverse=True)
        f = faces[0]

        det_score = float(getattr(f, "det_score", 0.0))
        bbox = f.bbox.astype(int).tolist()
        x1, y1, x2, y2 = bbox
        w = max(0, x2 - x1)
        h = max(0, y2 - y1)

        if det_score < self.min_det_score:
            return None
        if min(w, h) < self.min_face_size:
            return None

        H, W = bgr.shape[:2]
        x1c, y1c = max(0, x1), max(0, y1)
        x2c, y2c = min(W, x2), min(H, y2)
        face_crop = bgr[y1c:y2c, x1c:x2c]
        if face_crop.size == 0:
            return None
        blur = InsightFaceEmbedder._blur_score(face_crop)
        if blur < self.min_blur_score:
            return None

        if hasattr(f, "pose") and f.pose is not None:
            yaw = float(f.pose[1])
            pitch = float(f.pose[0])
        else:
            yaw, pitch = 0.0, 0.0

        aligned_112 = norm_crop(bgr, landmark=f.kps)

        tensor = self._torch.from_numpy(
            aligned_112.transpose(2, 0, 1)
        ).unsqueeze(0).float()
        tensor = (tensor - 127.5) / 128.0
        tensor = tensor.to(self.device)

        with self._torch.no_grad():
            output = self.rec_model(tensor)
            emb = output[0] if isinstance(output, (tuple, list)) else output
            emb = self._torch.nn.functional.normalize(emb, p=2, dim=1)

        emb_np = emb.cpu().numpy().flatten().astype(np.float32)

        return FaceEmbeddingResult(
            embedding=emb_np,
            det_score=det_score,
            blur_score=blur,
            bbox=(int(x1), int(y1), int(x2), int(y2)),
            yaw=yaw,
            pitch=pitch,
        )

    def embed_aligned(self, aligned_112: np.ndarray) -> Optional[np.ndarray]:
        batch = self.embed_aligned_batch([aligned_112])
        return batch[0] if batch else None

    def embed_aligned_batch(self, aligned_crops: Sequence[np.ndarray]) -> List[Optional[np.ndarray]]:
        if not aligned_crops:
            return []
        try:
            embs = self.batch_recognize(list(aligned_crops))
            return list(embs)
        except Exception:
            return [None] * len(aligned_crops)

    def batch_recognize(self, aligned_crops: List[np.ndarray]) -> List[np.ndarray]:
        if not aligned_crops:
            return []

        batch_np = np.stack(
            [c.transpose(2, 0, 1) for c in aligned_crops], axis=0
        ).astype(np.float32)
        tensor = self._torch.from_numpy(batch_np)
        tensor = (tensor - 127.5) / 128.0
        tensor = tensor.contiguous().to(self.device)

        with self._torch.no_grad():
            output = self.rec_model(tensor)
            emb = output[0] if isinstance(output, (tuple, list)) else output
            emb = self._torch.nn.functional.normalize(emb, p=2, dim=1)

        emb_np = emb.cpu().numpy().astype(np.float32)
        return [emb_np[i] for i in range(emb_np.shape[0])]

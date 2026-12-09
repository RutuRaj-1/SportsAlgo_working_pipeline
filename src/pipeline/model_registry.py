"""Verified local model & checkpoint enumeration for SportsAlgo CV pipeline."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src import config as cv_cfg

REPO_ROOT = Path(__file__).resolve().parents[2]
_SHA256_CACHE: Dict[str, Tuple[int, int, str]] = {}


def compute_sha256(path: Path) -> str:
    resolved = path.resolve()
    st = resolved.stat()
    key = str(resolved)
    cached = _SHA256_CACHE.get(key)
    if cached and cached[0] == st.st_size and cached[1] == st.st_mtime_ns:
        return cached[2]
    h = hashlib.sha256()
    with open(resolved, "rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    digest = h.hexdigest()
    _SHA256_CACHE[key] = (st.st_size, st.st_mtime_ns, digest)
    return digest


def safe_resolve_repo_path(rel_or_path: str) -> Path:
    raw = rel_or_path.strip()
    if not raw:
        raise ValueError("Model checkpoint path cannot be empty.")
    p = Path(raw)
    resolved = p.resolve() if p.is_absolute() else (REPO_ROOT / p).resolve()
    try:
        resolved.relative_to(REPO_ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"Model checkpoint path escapes repository root: {rel_or_path}") from exc
    return resolved


def enumerate_detector_checkpoints(include_sha256: bool = False) -> List[Dict[str, Any]]:
    """Discover genuine non-zero YOLO .pt checkpoints inside the repo."""
    candidates: List[Path] = []
    for base in (
        REPO_ROOT / "models",
        REPO_ROOT,
        REPO_ROOT / "Video Testing (Yolo Versions)" / "Models",
    ):
        if not base.exists():
            continue
        found = base.glob("*.pt") if base == REPO_ROOT else base.rglob("*.pt")
        candidates.extend(found)

    seen: set[str] = set()
    items: List[Dict[str, Any]] = []
    for p in sorted(candidates):
        if not p.is_file():
            continue
        rel = str(p.relative_to(REPO_ROOT)).replace("\\", "/")
        if rel in seen:
            continue
        seen.add(rel)
        size_b = p.stat().st_size
        name_low = p.name.lower()
        family = "yolo26" if "yolo26" in name_low else "yolo11" if "yolo11" in name_low else "yolov8"
        items.append(
            {
                "kind": "detector",
                "backend": "yolo26" if family in {"yolo26", "yolov8"} else "yolo11",
                "family": family,
                "filename": p.name,
                "relative_path": rel,
                "size_bytes": size_b,
                "size_mb": round(size_b / (1024 * 1024), 2),
                "valid_nonzero": size_b > 0,
                "sha256": compute_sha256(p) if (include_sha256 and size_b > 0) else None,
                "recommended": rel == "Video Testing (Yolo Versions)/Models/YOLO26m/yolo26m.pt",
            }
        )
    return items


def enumerate_reid_checkpoints(include_sha256: bool = False) -> List[Dict[str, Any]]:
    """Inspect registered Swin6/BPBReID & PRTreID arms against local disk state."""
    items: List[Dict[str, Any]] = []
    for backend_name, reg_key in cv_cfg.REID_BACKEND_WEIGHT.items():
        reg = cv_cfg.REID_WEIGHT_REGISTRY.get(reg_key, {})
        rel = str(reg.get("path", ""))
        p = (REPO_ROOT / rel) if rel else REPO_ROOT / "__missing__"
        exists = p.is_file()
        size_b = p.stat().st_size if exists else 0
        expected_size = int(reg.get("size") or 0)
        size_ok = bool(exists and (expected_size == 0 or size_b == expected_size))
        sha = compute_sha256(p) if (include_sha256 and exists and size_b > 0) else None
        items.append(
            {
                "kind": "reid",
                "backend": backend_name,
                "backbone": "swin_b" if backend_name in cv_cfg.REID_SWIN_BACKENDS else "hrnet32",
                "filename": p.name if rel else backend_name,
                "relative_path": rel.replace("\\", "/"),
                "exists": exists,
                "size_bytes": size_b,
                "size_mb": round(size_b / (1024 * 1024), 2) if exists else 0.0,
                "expected_size_bytes": expected_size,
                "integrity_match": size_ok,
                "expected_sha256_head": reg.get("sha256_head"),
                "sha256": sha,
            }
        )
    return items


def resolve_verified_detector(requested_path: Optional[str]) -> Dict[str, Any]:
    """
    Validate requested detector checkpoint explicitly.
    Never silently substitutes missing config defaults (e.g. models/yolo26l.pt).
    If requested_path is None, selects verified local recommendation if present.
    """
    available = enumerate_detector_checkpoints(include_sha256=False)
    by_rel = {item["relative_path"]: item for item in available}

    if requested_path is not None and requested_path.strip():
        resolved = safe_resolve_repo_path(requested_path)
        rel = str(resolved.relative_to(REPO_ROOT)).replace("\\", "/")
        if not resolved.is_file() or resolved.stat().st_size == 0:
            raise FileNotFoundError(
                f"Detector checkpoint '{rel}' is missing or empty on disk. "
                f"Available local detectors: {list(by_rel.keys())}"
            )
        item = by_rel.get(rel) or {
            "kind": "detector",
            "backend": "yolo11" if "yolo11" in resolved.name.lower() else "yolo26",
            "family": "custom",
            "filename": resolved.name,
            "relative_path": rel,
            "size_bytes": resolved.stat().st_size,
            "size_mb": round(resolved.stat().st_size / (1024 * 1024), 2),
            "valid_nonzero": True,
        }
        item["sha256"] = compute_sha256(resolved)
        return item

    # Explicit default lookup without silent substitution:
    default_rel = cv_cfg.PLAYER_MODEL_PATH.replace("\\", "/")
    if default_rel in by_rel:
        chosen = dict(by_rel[default_rel])
        chosen["sha256"] = compute_sha256(REPO_ROOT / default_rel)
        chosen["selection_note"] = "Configured src/config.py default detector present locally."
        return chosen

    preferred_order = [
        "Video Testing (Yolo Versions)/Models/YOLO26m/yolo26m.pt",
        "Video Testing (Yolo Versions)/Models/YOLO11m/yolo11m.pt",
        "Video Testing (Yolo Versions)/Models/YOLO8m/yolov8m.pt",
        "yolov8m.pt",
        "yolov8n.pt",
    ]
    for candidate in preferred_order:
        if candidate in by_rel:
            chosen = dict(by_rel[candidate])
            chosen["sha256"] = compute_sha256(REPO_ROOT / candidate)
            chosen["selection_note"] = (
                f"Configured default '{default_rel}' is missing locally; explicitly selected verified checkpoint '{candidate}'."
            )
            return chosen

    raise FileNotFoundError(
        f"No verified detector checkpoint found locally (configured default '{default_rel}' missing)."
    )


def resolve_verified_reid(requested_backend: Optional[str]) -> Optional[Dict[str, Any]]:
    """
    Validate requested Re-ID backend & checkpoint explicitly.
    Returns verified checkpoint metadata or None / raises FileNotFoundError when explicitly requested & missing.
    """
    reids = enumerate_reid_checkpoints(include_sha256=False)
    by_backend = {r["backend"]: r for r in reids}

    if requested_backend:
        if requested_backend not in by_backend:
            raise ValueError(
                f"Unknown Re-ID backend '{requested_backend}'. Supported: {list(by_backend.keys())}"
            )
        entry = dict(by_backend[requested_backend])
        if not entry["exists"] or not entry["integrity_match"]:
            raise FileNotFoundError(
                f"Requested Re-ID backend '{requested_backend}' checkpoint missing or invalid at '{entry['relative_path']}'."
            )
        entry["sha256"] = compute_sha256(REPO_ROOT / entry["relative_path"])
        return entry

    # Default priority: configured REID_BACKEND if present, else verified candidate swin6 on disk
    if cv_cfg.REID_BACKEND in by_backend and by_backend[cv_cfg.REID_BACKEND]["integrity_match"]:
        entry = dict(by_backend[cv_cfg.REID_BACKEND])
        entry["sha256"] = compute_sha256(REPO_ROOT / entry["relative_path"])
        return entry

    if "bpbreid_swin6_candidate" in by_backend and by_backend["bpbreid_swin6_candidate"]["integrity_match"]:
        entry = dict(by_backend["bpbreid_swin6_candidate"])
        entry["sha256"] = compute_sha256(REPO_ROOT / entry["relative_path"])
        entry["selection_note"] = (
            f"Configured default '{cv_cfg.REID_BACKEND}' missing locally; explicitly selected verified local checkpoint 'bpbreid_swin6_candidate'."
        )
        return entry

    return None

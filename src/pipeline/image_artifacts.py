"""Atomic, checksummed JPEG and JSON artifacts."""

import hashlib
import os
import tempfile
from pathlib import Path

import cv2

from src.storage.fs_retry import replace_with_retry


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        replace_with_retry(temporary, path)  # D16: transient Windows sharing violations
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_jpeg(path: Path, image, quality: int) -> tuple[str, int]:
    data = encode_jpeg(image, quality)
    sha256 = hashlib.sha256(data).hexdigest()
    write_image_bytes(path, data, sha256)
    return sha256, len(data)


def encode_jpeg(image, quality: int) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise OSError("JPEG encoding failed")
    return encoded.tobytes()


def write_image_bytes(path: Path, data: bytes, sha256: str) -> None:
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        atomic_write(path, data)

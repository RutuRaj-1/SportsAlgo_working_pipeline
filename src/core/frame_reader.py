from __future__ import annotations

import queue
import threading
from abc import ABC, abstractmethod
from typing import Iterator, List, Optional, Tuple

import cv2
import numpy as np

_EOF = (-1, None)  # type: ignore


class FrameReader(ABC):
    @abstractmethod
    def start(self) -> None:
        ...

    @abstractmethod
    def read(self) -> Tuple[bool, int, Optional[np.ndarray]]:
        ...

    @abstractmethod
    def close(self) -> None:
        ...


class SequentialFrameReader(FrameReader):
    def __init__(self, video_path: str, max_frame: int) -> None:
        self._video_path = video_path
        self._max_frame = max_frame
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_idx = -1

    def start(self) -> None:
        self._cap = cv2.VideoCapture(self._video_path)
        if not self._cap.isOpened():
            raise RuntimeError(f"Video not opening: {self._video_path}")
        self._frame_idx = -1
        print("[INFO] Frame reader: sequential (CPU decode)", flush=True)

    def read(self) -> Tuple[bool, int, Optional[np.ndarray]]:
        assert self._cap is not None
        ok, frame = self._cap.read()
        if not ok:
            return False, -1, None
        self._frame_idx += 1
        if self._frame_idx > self._max_frame:
            return False, -1, None
        return True, self._frame_idx, frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class PrefetchFrameReader(FrameReader):
    def __init__(self, video_path: str, max_frame: int, queue_size: int = 6) -> None:
        self._video_path = video_path
        self._max_frame = max_frame
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, queue_size))
        self._thread: Optional[threading.Thread] = None
        self._error: Optional[BaseException] = None
        self._closed = False

    def start(self) -> None:
        self._thread = threading.Thread(target=self._reader_loop, name="frame-prefetch", daemon=True)
        self._thread.start()
        print(f"[INFO] Frame reader: prefetch (queue_size={self._queue.maxsize})", flush=True)

    def _reader_loop(self) -> None:
        cap = cv2.VideoCapture(self._video_path)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Video not opening: {self._video_path}")
            frame_idx = -1
            while not self._closed:
                ok, frame = cap.read()
                if not ok:
                    self._queue.put(_EOF)
                    break
                frame_idx += 1
                if frame_idx > self._max_frame:
                    self._queue.put(_EOF)
                    break
                self._queue.put((frame_idx, frame.copy()))
        except BaseException as exc:
            self._error = exc
            self._queue.put(_EOF)
        finally:
            cap.release()

    def read(self) -> Tuple[bool, int, Optional[np.ndarray]]:
        frame_idx, frame = self._queue.get()
        if self._error is not None:
            raise self._error
        if frame_idx < 0:
            return False, -1, None
        return True, frame_idx, frame

    def close(self) -> None:
        self._closed = True
        if self._thread is not None:
            self._thread.join(timeout=30.0)
            self._thread = None


class SeekPrefetchFrameReader(FrameReader):
    def __init__(self, video_path: str, wanted_frames: List[int], queue_size: int = 6) -> None:
        self._video_path = video_path
        self._wanted: Iterator[int] = iter(sorted(set(wanted_frames)))
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, queue_size))
        self._thread: Optional[threading.Thread] = None
        self._error: Optional[BaseException] = None
        self._closed = False

    def start(self) -> None:
        self._thread = threading.Thread(target=self._reader_loop, name="frame-seek-prefetch", daemon=True)
        self._thread.start()
        print(f"[INFO] Frame reader: seek+prefetch (queue_size={self._queue.maxsize})", flush=True)

    def _reader_loop(self) -> None:
        cap = cv2.VideoCapture(self._video_path)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Video not opening: {self._video_path}")
            for target in self._wanted:
                if self._closed:
                    break
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(target))
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                self._queue.put((target, frame.copy()))
            self._queue.put(_EOF)
        except BaseException as exc:
            self._error = exc
            self._queue.put(_EOF)
        finally:
            cap.release()

    def read(self) -> Tuple[bool, int, Optional[np.ndarray]]:
        frame_idx, frame = self._queue.get()
        if self._error is not None:
            raise self._error
        if frame_idx < 0:
            return False, -1, None
        return True, frame_idx, frame

    def close(self) -> None:
        self._closed = True
        if self._thread is not None:
            self._thread.join(timeout=30.0)
            self._thread = None


def make_frame_reader(
    video_path: str,
    max_frame: int,
    wanted_frames: List[int],
    *,
    prefetch: bool,
    prefetch_qsize: int,
    seek: bool,
) -> FrameReader:
    if seek and wanted_frames:
        if prefetch:
            return SeekPrefetchFrameReader(video_path, wanted_frames, queue_size=prefetch_qsize)
        raise ValueError("seek mode requires prefetch reader (single owner of VideoCapture)")
    if prefetch:
        return PrefetchFrameReader(video_path, max_frame, queue_size=prefetch_qsize)
    return SequentialFrameReader(video_path, max_frame)

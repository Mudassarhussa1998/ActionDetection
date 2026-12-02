"""Thin OpenCV video helpers."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".mpg", ".mpeg", ".wmv", ".webm"}


@dataclass
class VideoInfo:
    fps: float
    n_frames: int
    width: int
    height: int

    @property
    def duration(self) -> float:
        return self.n_frames / self.fps if self.fps > 0 else 0.0


def probe(path: str | Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if fps <= 0 or fps > 240:  # broken container metadata
        fps = 25.0
    return VideoInfo(fps=float(fps), n_frames=n, width=w, height=h)


def iter_frames(path: str | Path, crop_x: tuple[int, int] | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (index, BGR frame). `crop_x=(x0, x1)` keeps a horizontal slice (e.g. UR Fall's RGB half)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video: {path}")
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if crop_x is not None:
                frame = frame[:, crop_x[0]:crop_x[1]]
            yield i, frame
            i += 1
    finally:
        cap.release()


def list_videos(root: str | Path) -> list[Path]:
    root = Path(root)
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS)

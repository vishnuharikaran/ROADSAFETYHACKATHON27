"""Video metadata inspection and frame sampling helpers."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np


def get_video_metadata(video_path: str | Path) -> dict[str, float | int]:
    """Read basic metadata (fps, frame count, duration, resolution) from a video."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()

    duration_s = (frame_count / fps) if fps > 0 else 0.0
    return {
        "fps": fps,
        "frame_count": frame_count,
        "duration_s": duration_s,
        "width": width,
        "height": height,
    }


def sample_frame_timestamps(
    video_path: str | Path,
    sample_every_n_frames: int = 5,
) -> list[tuple[int, float]]:
    """Return `(frame_idx, frame_time_s)` pairs for sampled frames without decoding images."""
    if sample_every_n_frames < 1:
        raise ValueError("sample_every_n_frames must be >= 1.")

    meta = get_video_metadata(video_path)
    fps = float(meta["fps"])
    frame_count = int(meta["frame_count"])
    if fps <= 0:
        raise ValueError(f"Video reports non-positive FPS ({fps}): {video_path}")

    return [
        (idx, idx / fps)
        for idx in range(0, frame_count, sample_every_n_frames)
    ]


def iter_sampled_frames(
    video_path: str | Path,
    sample_every_n_frames: int = 5,
    resize_width: int | None = 960,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield `(frame_idx, frame_time_s, frame_bgr)` for every Nth video frame."""
    if sample_every_n_frames < 1:
        raise ValueError("sample_every_n_frames must be >= 1.")

    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0:
            raise ValueError(f"Video reports non-positive FPS ({fps}): {path}")

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % sample_every_n_frames == 0:
                if resize_width is not None and frame.shape[1] > resize_width:
                    scale = resize_width / frame.shape[1]
                    new_h = max(1, int(round(frame.shape[0] * scale)))
                    frame = cv2.resize(frame, (resize_width, new_h), interpolation=cv2.INTER_AREA)
                yield frame_idx, frame_idx / fps, frame
            frame_idx += 1
    finally:
        cap.release()

"""Reading video files and judging whether their timestamps can be trusted."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import cv2
import numpy as np


class VideoError(Exception):
    """The file cannot be used as video."""


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    nominal_fps: float
    reported_frames: int  # from the file header; may be wrong


@dataclass(frozen=True)
class Frame:
    index: int
    time: float  # seconds, from the decoder's frame position
    image: np.ndarray


def probe(path: Path) -> VideoInfo:
    capture = cv2.VideoCapture(str(path))
    try:
        ok, image = capture.read() if capture.isOpened() else (False, None)
        if not ok:
            raise VideoError("could not read any frame; the file may be damaged or not a video")
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        height, width = image.shape[:2]
        return VideoInfo(width, height, fps if math.isfinite(fps) and fps > 0 else 0.0,
                         int(count) if math.isfinite(count) and count > 0 else 0)
    finally:
        capture.release()


def frames(path: Path, stride: int = 1) -> Iterator[Frame]:
    """Yield every stride-th frame. Skipped frames are still counted."""
    if stride < 1:
        raise ValueError("stride must be at least 1")
    capture = cv2.VideoCapture(str(path))
    try:
        index = 0
        while capture.grab():
            if index % stride == 0:
                time = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                ok, image = capture.retrieve()
                if not ok:
                    break
                yield Frame(index, time, image)
            index += 1
    finally:
        capture.release()


def timestamp_report(samples: list[tuple[int, float]]) -> dict:
    """samples = (frame index, time). Speed estimation must not use times that fail this.

    Passing only means the times are regular. It cannot show they match real time: an edited or
    sped-up video can have perfectly regular timestamps.
    """
    if len(samples) < 3:
        return {"regular": False, "reason": "too few frames to judge"}
    steps = []
    for (i0, t0), (i1, t1) in zip(samples, samples[1:]):
        if t1 <= t0:
            return {"regular": False, "reason": "timestamps repeat or go backwards"}
        steps.append((t1 - t0) / (i1 - i0))
    typical = median(steps)
    uneven = sum(abs(s - typical) > 0.25 * typical for s in steps) / len(steps)
    if uneven > 0.02:
        return {"regular": False, "reason": "frame spacing is uneven"}
    return {"regular": True, "reason": "frame spacing is even; real-time accuracy is not verified",
            "measured_fps": round(1 / typical, 3)}

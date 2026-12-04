"""A small tracker using ByteTrack's two-stage matching idea.

Confident detections are matched to tracks first; weak detections may then keep an existing
track alive but never start one. Motion is a smoothed constant velocity, not the Kalman filter
of the original ByteTrack, so this is not that implementation.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .detect import Detection

Box = tuple[float, float, float, float]

# Detectors often flip between these for one vehicle, so a track may continue across a group.
GROUPS = {"car": "four_wheeler", "bus": "four_wheeler", "truck": "four_wheeler",
          "motorcycle": "two_wheeler", "bicycle": "two_wheeler", "person": "person",
          "auto_rickshaw": "three_wheeler"}


def iou(a: Box, b: Box) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    overlap = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union > 0 else 0.0


@dataclass(frozen=True)
class TrackerConfig:
    high_score: float = 0.5   # first matching stage and new tracks
    low_score: float = 0.15   # second stage only
    min_iou: float = 0.25
    min_hits: int = 3         # detections needed before a track is reported
    max_gap: float = 1.0      # seconds a track survives without a match


@dataclass
class Track:
    id: int
    group: str
    box: Box
    time: float
    velocity: tuple[float, float] = (0.0, 0.0)  # pixels per second, box centre
    hits: int = 1
    votes: Counter = field(default_factory=Counter)

    @property
    def label(self) -> str:
        return self.votes.most_common(1)[0][0]

    def predict(self, time: float) -> Box:
        dx, dy = (v * (time - self.time) for v in self.velocity)
        x1, y1, x2, y2 = self.box
        return (x1 + dx, y1 + dy, x2 + dx, y2 + dy)

    def update(self, detection: Detection, time: float) -> None:
        elapsed = time - self.time
        if elapsed > 0:
            old, new = _centre(self.box), _centre(detection.box)
            measured = tuple((n - o) / elapsed for o, n in zip(old, new))
            weight = 1.0 if self.hits == 1 else 0.5
            self.velocity = tuple((1 - weight) * v + weight * m
                                  for v, m in zip(self.velocity, measured))
        self.box, self.time = detection.box, time
        self.hits += 1
        self.votes[detection.label] += detection.score


def _centre(box: Box) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


class Tracker:
    def __init__(self, config: TrackerConfig = TrackerConfig()):
        self.config = config
        self.tracks: list[Track] = []
        self._next_id = 1

    def update(self, detections: Sequence[Detection], time: float) -> list[tuple[Track, Detection]]:
        """Returns the confirmed tracks seen at this time, each with its detection."""
        cfg = self.config
        self.tracks = [t for t in self.tracks if time - t.time <= cfg.max_gap]
        usable = [d for d in detections if d.label in GROUPS]
        high = [d for d in usable if d.score >= cfg.high_score]
        low = [d for d in usable if cfg.low_score <= d.score < cfg.high_score]

        matched, free_tracks, free_high = self._match(self.tracks, high, time)
        second, _, _ = self._match(free_tracks, low, time)
        for track, detection in matched + second:
            track.update(detection, time)

        seen = matched + second
        for detection in free_high:
            track = Track(self._next_id, GROUPS[detection.label], detection.box, time,
                          votes=Counter({detection.label: detection.score}))
            self._next_id += 1
            self.tracks.append(track)
            seen.append((track, detection))
        return [(t, d) for t, d in seen if t.hits >= cfg.min_hits]

    def _match(self, tracks: list[Track], detections: list[Detection], time: float):
        if not tracks or not detections:
            return [], list(tracks), list(detections)
        overlap = np.zeros((len(tracks), len(detections)))
        for row, track in enumerate(tracks):
            predicted = track.predict(time)
            for column, detection in enumerate(detections):
                if GROUPS[detection.label] == track.group:
                    overlap[row, column] = iou(predicted, detection.box)
        rows, columns = linear_sum_assignment(overlap, maximize=True)
        pairs = [(r, c) for r, c in zip(rows, columns) if overlap[r, c] >= self.config.min_iou]
        used_rows = {r for r, _ in pairs}
        used_columns = {c for _, c in pairs}
        return (
            [(tracks[r], detections[c]) for r, c in pairs],
            [t for i, t in enumerate(tracks) if i not in used_rows],
            [d for i, d in enumerate(detections) if i not in used_columns],
        )

"""Finding and reading number plates.

Two small interfaces, so any detector or reader can be swapped in:

    PlateDetector.find(vehicle_crop)  -> [(box, score), ...]
    PlateReader.read(plate_crop)      -> one {character: probability} per plate position

The ONNX adapters match the published open-image-models plate detector and the fast-plate-ocr
"cct_s_v2_global" reader. Their file shapes are checked when a model is used.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .detect import ModelError, default_threads
from .manifest import file_sha256

DETECTOR_FILE = "plates/yolo-v9-t-640-license-plates-end2end.onnx"
READER_FILE = "plates/cct_s_v2_global.onnx"  # used alone when the pair below is not installed
READER_FILES = ("plates/cct_s_v1_global.onnx", "plates/cct_xs_v2_global.onnx")  # averaged

# From the reader's published plate config (cct_s_v2_global_plate_config.yaml).
ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
PAD = "_"
SLOTS = 10
SLOT_COUNTS = (9, 10)  # slots in the published readers we accept
READER_HEIGHT, READER_WIDTH = 64, 128
KEEP_PROBABILITY = 1e-3


class PlateDetector(Protocol):
    name: str
    fingerprint: str

    def find(self, image: np.ndarray) -> list[tuple[tuple[float, float, float, float], float]]: ...


class PlateReader(Protocol):
    name: str
    fingerprint: str

    def read(self, plate: np.ndarray) -> tuple[dict[str, float], ...]: ...


def _session(path: Path):
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = default_threads()
    wanted = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    available = onnxruntime.get_available_providers()
    return onnxruntime.InferenceSession(
        str(path), options, providers=[p for p in wanted if p in available])


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, float, float]:
    """Resize keeping shape, then pad to a square. Returns the canvas, scale and padding."""
    height, width = image.shape[:2]
    scale = min(size / height, size / width)
    new_width, new_height = round(width * scale), round(height * scale)
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    left, top = (size - new_width) / 2, (size - new_height) / 2
    canvas = np.full((size, size, 3), 114, np.uint8)
    y, x = round(top - 0.1), round(left - 0.1)
    canvas[y:y + new_height, x:x + new_width] = resized
    return canvas, scale, x, y


class OnnxPlateDetector:
    def __init__(self, path: Path, min_score: float = 0.35, session=None):
        self._session = session or _session(path)
        entry = self._session.get_inputs()[0]
        self._input = entry.name
        side = entry.shape[-1]
        self._size = side if isinstance(side, int) else 640
        self.min_score = min_score
        self.name = f"plate detector ({path.name})"
        self.fingerprint = file_sha256(path) if path.is_file() else "0" * 64

    def find(self, image: np.ndarray) -> list[tuple[tuple[float, float, float, float], float]]:
        canvas, scale, left, top = letterbox(image, self._size)
        tensor = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        output = self._session.run(None, {self._input: np.ascontiguousarray(tensor)})[0]
        # End-to-end export: one row per plate as batch, x1, y1, x2, y2, class, score.
        if output.ndim != 2 or (len(output) and output.shape[1] != 7):
            raise ModelError(f"unexpected plate detector output shape {output.shape}")
        height, width = image.shape[:2]
        found = []
        for row in output:
            score = float(row[6])
            if score < self.min_score:
                continue
            x1, x2 = np.clip((row[[1, 3]] - left) / scale, 0, width)
            y1, y2 = np.clip((row[[2, 4]] - top) / scale, 0, height)
            if x2 - x1 >= 4 and y2 - y1 >= 4:
                found.append(((float(x1), float(y1), float(x2), float(y2)), score))
        return sorted(found, key=lambda f: -f[1])


def characters(probabilities: np.ndarray) -> tuple[dict[str, float], ...]:
    """(slots, alphabet) probabilities to the voter's input, without trailing empty slots."""
    best = [ALPHABET[i] for i in probabilities.argmax(axis=1)]
    length = len("".join(best).rstrip(PAD))
    result = []
    for slot in probabilities[:length]:
        position = {c: float(p) for c, p in zip(ALPHABET, slot)
                    if c != PAD and p >= KEEP_PROBABILITY}
        if not position:  # the reader saw a gap in the middle of the plate
            return ()
        result.append(position)
    return tuple(result)


def _plate_head(outputs: list[np.ndarray]) -> np.ndarray:
    """The (slots, alphabet) probabilities of the first picture, found by shape.

    Published readers differ: some give 10 slots and a region output, others 9 slots and nothing
    else. A flat (1, slots x alphabet) array is also accepted.
    """
    found = []
    for output in outputs:
        if output.ndim == 3 and output.shape[-1] == len(ALPHABET) and output.shape[1] in SLOT_COUNTS:
            found.append(output[0])
        elif output.ndim == 2 and output.shape[1] in {s * len(ALPHABET) for s in SLOT_COUNTS}:
            found.append(output[0].reshape(-1, len(ALPHABET)))
    if len(found) != 1:
        raise ModelError("unexpected plate reader outputs: " + ", ".join(str(o.shape) for o in outputs))
    return found[0].astype(np.float64)


class OnnxPlateReader:
    def __init__(self, path: Path, session=None):
        self._session = session or _session(path)
        self._input = self._session.get_inputs()[0].name
        self.name = f"plate reader ({path.name})"
        self.fingerprint = file_sha256(path) if path.is_file() else "0" * 64

    def read(self, plate: np.ndarray) -> tuple[dict[str, float], ...]:
        resized = cv2.resize(plate, (READER_WIDTH, READER_HEIGHT), interpolation=cv2.INTER_LINEAR)
        tensor = np.ascontiguousarray(resized[:, :, ::-1][None]).astype(np.uint8)
        outputs = self._session.run(None, {self._input: tensor})
        probabilities = _plate_head(outputs)
        sums = probabilities.sum(axis=1, keepdims=True)
        if (probabilities < -1e-6).any() or not np.allclose(sums, 1, atol=1e-2):
            raise ModelError("plate reader output is not a set of probabilities")
        return characters(probabilities)


def average_readings(readings: list[tuple]) -> tuple[dict[str, float], ...]:
    """Several readers' output for ONE picture, as one reading.

    Readers that disagree on the length lose to the length with the most total confidence; the
    rest are averaged slot by slot. One picture stays one piece of evidence for the voter.
    """
    readings = [r for r in readings if r]
    if not readings:
        return ()
    weight: dict[int, float] = {}
    for r in readings:
        confidence = float(np.exp(np.mean([np.log(max(p.values())) for p in r])))
        weight[len(r)] = weight.get(len(r), 0.0) + confidence
    length = max(weight, key=weight.get)
    same = [r for r in readings if len(r) == length]
    result = []
    for slot in range(length):
        keys = {k for r in same for k in r[slot]}
        result.append({k: sum(r[slot].get(k, 1e-4) for r in same) / len(same) for k in keys})
    return tuple(result)


class EnsembleReader:
    """Two or more published readers whose answers for one picture are averaged."""

    def __init__(self, readers: list[PlateReader]):
        if not readers:
            raise ModelError("an ensemble needs at least one reader")
        self.readers = readers
        self.name = " + ".join(r.name for r in readers)
        self.fingerprint = hashlib.sha256("".join(r.fingerprint for r in readers).encode()).hexdigest()

    def read(self, plate: np.ndarray) -> tuple[dict[str, float], ...]:
        return average_readings([r.read(plate) for r in self.readers])


# A plate box less wide than this, relative to its height, is treated as two rows.
TWO_LINE_ASPECT = 2.3


def row_split(plate: np.ndarray) -> int:
    """The row between the two lines: the quietest line of pixels near the middle."""
    grey = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY).astype(np.float32)
    detail = np.abs(np.diff(grey, axis=1)).mean(axis=1)
    height = grey.shape[0]
    low, high = int(height * 0.38), int(height * 0.62)
    return low + int(np.argmin(detail[low:high + 1]))


def column_split(plate: np.ndarray) -> int:
    """The gap between two characters near the middle: the quietest column of pixels."""
    grey = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY).astype(np.float32)
    detail = np.abs(np.diff(grey, axis=0)).mean(axis=0)
    width = grey.shape[1]
    low, high = int(width * 0.40), int(width * 0.60)
    return low + int(np.argmin(detail[low:high + 1]))


def read_lines(reader: PlateReader, plate: np.ndarray, aspect: float) -> tuple[tuple, int]:
    """Read a plate crop in two pieces. Returns the characters and the number of rows.

    The reader squeezes its input into one small fixed shape. A two-row plate is split between
    its rows. A one-row plate is split into left and right halves, which gives each character
    about twice as many input pixels. See docs/plate-reading.md for what was measured.
    """
    rows = 1 if aspect >= TWO_LINE_ASPECT else 2
    if plate.shape[0] < 12 or plate.shape[1] < 24:
        return reader.read(plate), rows
    if rows == 2:
        split = row_split(plate)
        pieces = plate[:split], plate[split:]
    else:
        split = column_split(plate)
        pieces = plate[:, :split], plate[:, split:]
    first, second = (reader.read(piece) for piece in pieces)
    if not first or not second:  # half a plate must never pass as a whole one
        return (), rows
    return tuple(first) + tuple(second), rows


class PlateEngine:
    def __init__(self, detector: PlateDetector, reader: PlateReader):
        self.detector = detector
        self.reader = reader


def reader_files(models: Path) -> tuple[str, ...]:
    """The readers to use: the pair if both are installed, else the single first-choice reader."""
    if all((models / f).is_file() for f in READER_FILES):
        return READER_FILES
    return (READER_FILE,)


def plate_engine_status(models: Path) -> tuple[bool, str]:
    missing = [f for f in (DETECTOR_FILE, *reader_files(models)) if not (models / f).is_file()]
    if missing:
        return False, ("Plate models are not installed, so vehicles are listed without plates. "
                       f"Missing in {models}: {', '.join(missing)}")
    return True, ""


def load_plate_engine(models: Path) -> PlateEngine:
    readers = [OnnxPlateReader(models / f) for f in reader_files(models)]
    return PlateEngine(OnnxPlateDetector(models / DETECTOR_FILE),
                       readers[0] if len(readers) == 1 else EnsembleReader(readers))

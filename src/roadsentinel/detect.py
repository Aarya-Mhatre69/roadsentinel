"""Object detection behind a small interface, with a D-FINE (ONNX) implementation."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .manifest import file_sha256

# COCO class ids as used by the D-FINE COCO checkpoints.
# COCO has no auto-rickshaw class, so those will be missed or given another label.
COCO_CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
NUM_CLASSES = 80
INPUT_SIZE = 640


class ModelError(Exception):
    """The model file does not behave as this adapter expects."""


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in source pixels
    label: str
    score: float


class Detector(Protocol):
    name: str
    fingerprint: str

    def detect(self, image: np.ndarray) -> list[Detection]: ...


def preprocess(image: np.ndarray) -> np.ndarray:
    """BGR image to the model input: 640x640 RGB scaled to 0..1, no mean/std normalisation."""
    resized = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


def decode(logits: np.ndarray, boxes: np.ndarray, width: int, height: int,
           min_score: float) -> list[Detection]:
    """logits: (queries, 80). boxes: (queries, 4) as centre x, centre y, width, height in 0..1."""
    scores = 1 / (1 + np.exp(-np.clip(logits, -50, 50)))
    classes = scores.argmax(axis=1)
    best = scores[np.arange(len(scores)), classes]
    found = []
    for query in np.flatnonzero(best >= min_score):
        label = COCO_CLASSES.get(int(classes[query]))
        if label is None:
            continue
        cx, cy, w, h = boxes[query]
        x1, x2 = np.clip([(cx - w / 2) * width, (cx + w / 2) * width], 0, width)
        y1, y2 = np.clip([(cy - h / 2) * height, (cy + h / 2) * height], 0, height)
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            found.append(Detection((float(x1), float(y1), float(x2), float(y2)),
                                   label, float(best[query])))
    return found


def pick_outputs(outputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Find class scores and boxes by shape, since the published files do not name them."""
    logits = [o for o in outputs if o.ndim == 3 and o.shape[2] == NUM_CLASSES]
    boxes = [o for o in outputs if o.ndim == 3 and o.shape[2] == 4]
    if len(logits) != 1 or len(boxes) != 1 or logits[0].shape[1] != boxes[0].shape[1]:
        shapes = ", ".join(str(o.shape) for o in outputs)
        raise ModelError(f"unexpected model outputs: {shapes}")
    return logits[0][0], boxes[0][0]


def default_threads() -> int:
    """Half the logical processors, at most 6.

    Measured on an i5-13420H: 6 threads took about 425 ms per frame, while ONNX Runtime's
    default and 8 threads both took over 1,100 ms. Other machines may differ.
    """
    configured = os.environ.get("ROADSENTINEL_THREADS", "")
    if configured.isdigit() and int(configured) > 0:
        return int(configured)
    return max(1, min(6, (os.cpu_count() or 2) // 2))


class DFineOnnx:
    def __init__(self, path: Path, min_score: float = 0.15, session=None):
        if session is None:
            import onnxruntime

            wanted = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            available = onnxruntime.get_available_providers()
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = default_threads()
            session = onnxruntime.InferenceSession(
                str(path), options, providers=[p for p in wanted if p in available])
        inputs = session.get_inputs()
        if len(inputs) != 1:
            raise ModelError(f"expected one model input, found {len(inputs)}")
        self._session = session
        self._input = inputs[0].name
        self.min_score = min_score
        self.device = session.get_providers()[0].replace("ExecutionProvider", "")
        self.name = f"D-FINE ONNX ({path.parent.name}/{path.name}, {self.device})"
        self.fingerprint = file_sha256(path)

    def detect(self, image: np.ndarray) -> list[Detection]:
        outputs = self._session.run(None, {self._input: preprocess(image)})
        logits, boxes = pick_outputs(outputs)
        height, width = image.shape[:2]
        return decode(logits, boxes, width, height, self.min_score)

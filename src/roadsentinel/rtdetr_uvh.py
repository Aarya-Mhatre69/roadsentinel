"""EXPERIMENTAL: run IISc's UVH-26 RT-DETRv2-S weights for benchmark comparison.

Needs PyTorch and Transformers. The original weight names are converted to the names used by the
RT-DETRv2 code in Transformers. Loading fails unless every weight on both sides is accounted for.
That check cannot prove the conversion is right, so compare results with published figures.

Developed with PyTorch 2.3.0 and Transformers 5.2.0. Transformers asks for PyTorch 2.4 or newer;
on older versions this module overrides that check, which is unsupported.
"""

from __future__ import annotations

import pickle
import re
import types
from pathlib import Path

import numpy as np

from .detect import Detection
from .manifest import file_sha256

# Everything the published checkpoint imports, found by reading its pickle without running it.
ALLOWED_IMPORTS = {
    ("collections", "Counter"), ("collections", "OrderedDict"), ("torch", "BoolStorage"),
    ("torch", "FloatStorage"), ("torch", "LongStorage"), ("torch._utils", "_rebuild_tensor_v2"),
}
# Class index = category id in the UVH-26 label file; index 0 is unused.
CLASSES = ("", "Hatchback", "Sedan", "SUV", "MUV", "Bus", "Truck", "Three-wheeler",
           "Two-wheeler", "LCV", "Mini-bus", "Tempo-traveller", "Bicycle", "Van", "Others")


class _StrictUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED_IMPORTS:
            raise pickle.UnpicklingError(f"refused to import {module}.{name}")
        return super().find_class(module, name)


def load_state(path: Path) -> dict:
    """The averaged (EMA) weights, as IISc's inference script uses. Imports are allow-listed."""
    import torch

    strict = types.SimpleNamespace(
        __name__="pickle", Unpickler=_StrictUnpickler,
        load=lambda handle, **kwargs: _StrictUnpickler(handle, **kwargs).load())
    # weights_only=False with our own unpickler: only ALLOWED_IMPORTS can be reached.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, pickle_module=strict)
    return checkpoint["ema"]["module"]


RENAMES = [(re.compile(pattern), replacement) for pattern, replacement in [
    (r"^backbone\.conv1\.conv1_(\d)\.",
     lambda m: f"model.backbone.model.embedder.embedder.{int(m[1]) - 1}."),
    (r"^backbone\.res_layers\.(\d)\.blocks\.(\d)\.branch2a\.",
     r"model.backbone.model.encoder.stages.\1.layers.\2.layer.0."),
    (r"^backbone\.res_layers\.(\d)\.blocks\.(\d)\.branch2b\.",
     r"model.backbone.model.encoder.stages.\1.layers.\2.layer.1."),
    # The first block of stages 1-3 pools before its shortcut convolution.
    (r"^backbone\.res_layers\.(\d)\.blocks\.(\d)\.short\.conv\.(?=(conv|norm)\.)",
     r"model.backbone.model.encoder.stages.\1.layers.\2.shortcut.1."),
    (r"^backbone\.res_layers\.(\d)\.blocks\.(\d)\.short\.",
     r"model.backbone.model.encoder.stages.\1.layers.\2.shortcut."),
    (r"^(encoder|decoder)\.input_proj\.(\d)\.conv\.", r"model.\1_input_proj.\2.0."),
    (r"^(encoder|decoder)\.input_proj\.(\d)\.norm\.", r"model.\1_input_proj.\2.1."),
    (r"^encoder\.encoder\.(\d)\.", r"model.encoder.aifi.\1."),
    (r"^encoder\.", r"model.encoder."),
    (r"^decoder\.decoder\.", r"model.decoder."),
    (r"^decoder\.query_pos_head\.", r"model.decoder.query_pos_head."),
    (r"^decoder\.enc_output\.proj\.", r"model.enc_output.0."),
    (r"^decoder\.enc_output\.norm\.", r"model.enc_output.1."),
    (r"^decoder\.dec_score_head\.", r"model.decoder.class_embed."),
    (r"^decoder\.dec_bbox_head\.", r"model.decoder.bbox_embed."),
    (r"^decoder\.", r"model."),
]]
# Backbone weights have their own names for the convolution and its normalisation.
BACKBONE_PARTS = ((".conv.", ".convolution."), (".norm.", ".normalization."))
LAYER_PARTS = (
    (".cross_attn.num_points_scale", ".encoder_attn.n_points_scale"),
    (".cross_attn.", ".encoder_attn."),
    (".self_attn.out_proj.", ".self_attn.o_proj."),
    (".linear1.", ".mlp.fc1."),
    (".linear2.", ".mlp.fc2."),
)
ENCODER_NORMS = ((".norm1.", ".self_attn_layer_norm."), (".norm2.", ".final_layer_norm."))
DECODER_NORMS = ((".norm1.", ".self_attn_layer_norm."), (".norm2.", ".encoder_attn_layer_norm."),
                 (".norm3.", ".final_layer_norm."))


def rename(key: str) -> str:
    for pattern, replacement in RENAMES:
        if pattern.search(key):
            key = pattern.sub(replacement, key, count=1)
            break
    else:
        raise ValueError(f"no rule for weight {key}")
    parts: tuple = ()
    if key.startswith("model.backbone."):
        parts = BACKBONE_PARTS
    elif key.startswith("model.encoder.aifi."):
        parts = LAYER_PARTS + ENCODER_NORMS
    elif key.startswith("model.decoder.layers."):
        parts = LAYER_PARTS + DECODER_NORMS
    for old, new in parts:
        key = key.replace(old, new)
    return key


def _skipped(key: str) -> bool:
    # Anchors are recomputed by Transformers; the backbone uses frozen normalisation.
    return key in ("decoder.anchors", "decoder.valid_mask") or (
        key.startswith("backbone.") and key.endswith("num_batches_tracked"))


def convert(source: dict, wanted: dict) -> dict:
    """Map source weights onto the names and shapes in `wanted`, or raise."""
    result: dict = {}

    def place(name, value):
        if name not in wanted:
            raise ValueError(f"converted name is not in the model: {name}")
        if tuple(wanted[name].shape) != tuple(value.shape):
            raise ValueError(f"shape of {name}: {tuple(value.shape)} != {tuple(wanted[name].shape)}")
        if name in result:
            raise ValueError(f"two weights map to {name}")
        result[name] = value

    for key, value in source.items():
        if _skipped(key):
            continue
        if ".self_attn.in_proj_" in key:
            # PyTorch stores query, key and value in one block, in that order.
            kind = key.rsplit("_", 1)[1]
            stem = rename(key.replace(f"in_proj_{kind}", ""))
            for letter, piece in zip("qkv", value.chunk(3, dim=0)):
                place(f"{stem}{letter}_proj.{kind}", piece)
            continue
        place(rename(key), value)

    # Transformers lists the shared prediction heads a second time without the prefix.
    for name in wanted:
        for head in ("class_embed.", "bbox_embed."):
            if name.startswith(head) and f"model.decoder.{name}" in result:
                result[name] = result[f"model.decoder.{name}"]
    missing = sorted(set(wanted) - set(result))
    if missing:
        raise ValueError(f"{len(missing)} model weights were not supplied, e.g. {missing[:4]}")
    return result


def _transformers_classes():
    import warnings

    from transformers.utils import import_utils

    if not import_utils.is_torch_available():
        warnings.warn("overriding Transformers' PyTorch version check (unsupported)", stacklevel=2)
        import transformers.utils

        always = lambda: True
        import_utils.is_torch_available = always
        transformers.utils.is_torch_available = always
        import_utils.BACKENDS_MAPPING["torch"] = (always, import_utils.BACKENDS_MAPPING["torch"][1])
    from transformers.models.rt_detr.configuration_rt_detr_resnet import RTDetrResNetConfig
    from transformers.models.rt_detr_v2.configuration_rt_detr_v2 import RTDetrV2Config
    from transformers.models.rt_detr_v2.modeling_rt_detr_v2 import RTDetrV2ForObjectDetection

    return RTDetrResNetConfig, RTDetrV2Config, RTDetrV2ForObjectDetection


def build_model(path: Path):
    backbone_config, model_config, model_class = _transformers_classes()
    config = model_config(
        backbone_config=backbone_config(
            embedding_size=64, hidden_sizes=[64, 128, 256, 512], depths=[2, 2, 2, 2],
            layer_type="basic", out_indices=[2, 3, 4]),
        encoder_in_channels=[128, 256, 512], hidden_expansion=0.5, decoder_layers=3,
        num_labels=len(CLASSES))
    model = model_class(config)
    model.load_state_dict(convert(load_state(path), model.state_dict()), strict=True)
    return model.eval()


def decode(logits: np.ndarray, boxes: np.ndarray, width: int, height: int,
           min_score: float) -> list[Detection]:
    """One class per query, the same way this project decodes D-FINE.

    IISc's script instead ranks every query-and-class pair, which can give one box two classes.
    """
    scores = 1 / (1 + np.exp(-np.clip(logits, -50, 50)))
    classes = scores.argmax(axis=1)
    best = scores[np.arange(len(scores)), classes]
    found = []
    for query in np.flatnonzero((best >= min_score) & (classes > 0)):
        cx, cy, w, h = boxes[query]
        x1, x2 = np.clip([(cx - w / 2) * width, (cx + w / 2) * width], 0, width)
        y1, y2 = np.clip([(cy - h / 2) * height, (cy + h / 2) * height], 0, height)
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            found.append(Detection((float(x1), float(y1), float(x2), float(y2)),
                                   CLASSES[int(classes[query])], float(best[query])))
    return found


class UvhRtDetr:
    def __init__(self, path: Path, min_score: float = 0.15):
        self._model = build_model(path)
        self.min_score = min_score
        self.name = f"IISc RT-DETRv2-S UVH-26-MV ({path.name}, PyTorch, converted)"
        self.fingerprint = file_sha256(path)

    def detect(self, image: np.ndarray) -> list[Detection]:
        import torch
        from PIL import Image

        height, width = image.shape[:2]
        # As IISc's script: RGB, resized to 640x640 with PIL, scaled to 0..1.
        resized = Image.fromarray(image[:, :, ::-1].copy()).resize((640, 640), Image.BILINEAR)
        pixels = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
        # Passed as bytes because older PyTorch builds cannot read NumPy 2 arrays directly.
        tensor = torch.frombuffer(bytearray(np.ascontiguousarray(pixels).tobytes()),
                                  dtype=torch.float32).view(1, 3, 640, 640)
        with torch.inference_mode():
            output = self._model(pixel_values=tensor)
        logits = np.array(output.logits[0].tolist(), dtype=np.float32)
        boxes = np.array(output.pred_boxes[0].tolist(), dtype=np.float32)
        return decode(logits, boxes, width, height, self.min_score)


# For tracking in the app. "Others" is left out.
APP_LABELS = {
    "Two-wheeler": "motorcycle", "Bicycle": "bicycle", "Three-wheeler": "auto_rickshaw",
    "Hatchback": "car", "Sedan": "car", "SUV": "car", "MUV": "car", "Van": "car",
    "Tempo-traveller": "car", "Bus": "bus", "Mini-bus": "bus", "Truck": "truck", "LCV": "truck",
}


class UvhVehicles(UvhRtDetr):
    """The same model with the labels the tracker uses. It finds no people."""

    def detect(self, image: np.ndarray) -> list[Detection]:
        return [Detection(d.box, APP_LABELS[d.label], d.score)
                for d in super().detect(image) if d.label in APP_LABELS]

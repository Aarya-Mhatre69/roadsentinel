"""The weight converter's rules. No PyTorch or model file is needed here."""

import pickle
import io

import pytest

from roadsentinel import bench, rtdetr_uvh


@pytest.mark.parametrize("old, new", [
    ("backbone.conv1.conv1_2.conv.weight",
     "model.backbone.model.embedder.embedder.1.convolution.weight"),
    ("backbone.res_layers.0.blocks.0.short.norm.bias",
     "model.backbone.model.encoder.stages.0.layers.0.shortcut.normalization.bias"),
    ("backbone.res_layers.2.blocks.0.short.conv.conv.weight",
     "model.backbone.model.encoder.stages.2.layers.0.shortcut.1.convolution.weight"),
    ("backbone.res_layers.3.blocks.1.branch2b.norm.running_var",
     "model.backbone.model.encoder.stages.3.layers.1.layer.1.normalization.running_var"),
    ("encoder.input_proj.1.norm.weight", "model.encoder_input_proj.1.1.weight"),
    ("encoder.encoder.0.layers.0.norm2.weight",
     "model.encoder.aifi.0.layers.0.final_layer_norm.weight"),
    ("encoder.fpn_blocks.0.conv1.norm.weight", "model.encoder.fpn_blocks.0.conv1.norm.weight"),
    ("decoder.decoder.layers.2.norm2.bias",
     "model.decoder.layers.2.encoder_attn_layer_norm.bias"),
    ("decoder.decoder.layers.0.cross_attn.num_points_scale",
     "model.decoder.layers.0.encoder_attn.n_points_scale"),
    ("decoder.dec_bbox_head.1.layers.2.weight", "model.decoder.bbox_embed.1.layers.2.weight"),
    ("decoder.enc_score_head.bias", "model.enc_score_head.bias"),
    ("decoder.query_pos_head.layers.0.weight", "model.decoder.query_pos_head.layers.0.weight"),
])
def test_weight_names(old, new):
    assert rtdetr_uvh.rename(old) == new


def test_unknown_weight_is_an_error():
    with pytest.raises(ValueError):
        rtdetr_uvh.rename("neck.something.weight")


def test_loader_refuses_other_imports():
    payload = pickle.dumps(print)
    with pytest.raises(pickle.UnpicklingError, match="refused"):
        rtdetr_uvh._StrictUnpickler(io.BytesIO(payload)).load()


def test_class_names_follow_label_ids_and_all_have_a_mapping():
    assert len(rtdetr_uvh.CLASSES) == 15
    assert rtdetr_uvh.CLASSES[7] == "Three-wheeler"
    assert set(rtdetr_uvh.CLASSES[1:]) <= set(bench.SOURCE_GROUPS)


def test_prediction_without_a_group_counts_only_as_a_vehicle():
    box = (0, 0, 10, 10)
    report = bench.score({"a.png": [(box, "LCV")]},
                         {"a.png": [{"box": list(box), "group": None, "score": 0.9}]})
    assert report["any_vehicle"]["recall"] == 1
    assert report["groups"]["heavy"]["precision"] is None


def test_every_class_the_app_uses_is_a_vehicle_the_pipeline_and_tracker_accept():
    from roadsentinel.pipeline import VEHICLE_LABELS
    from roadsentinel.track import GROUPS

    assert set(rtdetr_uvh.APP_LABELS) == set(rtdetr_uvh.CLASSES[1:]) - {"Others"}
    assert set(rtdetr_uvh.APP_LABELS.values()) <= VEHICLE_LABELS <= set(GROUPS)
    assert "person" not in VEHICLE_LABELS

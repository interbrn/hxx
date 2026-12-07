"""Regression coverage for multiscale feature routing and the truncated IR backbone."""

from contextlib import ExitStack

import pytest
import torch

from tools.experiment_registry import EXPERIMENT_REGISTRY
from tools.run_ratio2_jkl import EXPERIMENTS
from ultralytics import YOLO
from ultralytics.nn.modules.fusion_jkl import NativeCrossLayerConcatFusion


@pytest.mark.parametrize(
    ("group", "sources", "has_ir_p5"),
    [
        ("J", {"p3": "p2", "p4": "p3", "p5": "p4"}, False),
        ("K", {"p3": "p2", "p4": "p3"}, True),
        ("L", {"p3": "p2", "p5": "p4"}, False),
    ],
)
def test_multiscale_fusion_uses_the_declared_native_tensors(group, sources, has_ir_p5):
    model = YOLO(EXPERIMENT_REGISTRY[EXPERIMENTS[group]]["model"]).model.eval()
    actual_sources = {
        stage: fusion.ir_stage
        for stage, fusion in model.fusion_convs.items()
        if isinstance(fusion, NativeCrossLayerConcatFusion)
    }
    assert actual_sources == sources
    assert len(model.backbone_rgb) == 9
    assert len(model.backbone_ir) == (9 if has_ir_p5 else 7)

    ir_features = {}
    fusion_inputs = {}
    with ExitStack() as hooks:
        for source in sources.values():
            layer = model.backbone_ir[model.FUSION_LAYER_INDICES[source]]
            hooks.enter_context(layer.register_forward_hook(
                lambda module, inputs, output, source=source: ir_features.update({source: output})
            ))
        for stage in sources:
            hooks.enter_context(model.fusion_convs[stage].register_forward_pre_hook(
                lambda module, inputs, stage=stage: fusion_inputs.update({stage: inputs})
            ))
        with torch.inference_mode():
            _, detection_scales = model(torch.zeros(1, 6, 480, 640))

    assert [tuple(scale.shape[-2:]) for scale in detection_scales] == [
        (120, 160), (60, 80), (30, 40), (15, 20)
    ]
    expected_grids = {"p3": (60, 80), "p4": (30, 40), "p5": (15, 20)}
    for stage, source in sources.items():
        rgb, ir = fusion_inputs[stage]
        assert ir is ir_features[source]
        assert rgb.shape[-2:] == ir.shape[-2:] == expected_grids[stage]


def test_native_fusion_rejects_a_grid_mismatch():
    fusion = NativeCrossLayerConcatFusion(4, 2, "p4")
    with pytest.raises(ValueError, match="equal grids"):
        fusion(torch.zeros(1, 4, 15, 20), torch.zeros(1, 2, 8, 10))

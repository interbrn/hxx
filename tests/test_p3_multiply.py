from pathlib import Path

import pytest
import torch
from torch import nn

from tools.experiment_registry import EXPERIMENT_REGISTRY
from ultralytics import YOLO
from ultralytics.nn.modules.cross_resolution import DirectConcatFusion
from ultralytics.nn.modules.p3_multiply import P3MultiplyFusion


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("mean_center", [False, True])
def test_p3_interaction_matches_tiles(mean_center):
    fusion = P3MultiplyFusion(1, mean_center=mean_center)
    fusion.rgb_project = nn.Identity()
    fusion.ir_project = nn.Identity()
    rgb = torch.tensor([[[[0.8, 0.4, 2.0, 6.0], [0.4, 0.4, 10.0, 14.0]]]])
    ir = torch.tensor([[[[0.5, 2.0]]]])

    interaction = fusion._interaction(rgb, ir)
    if mean_center:
        expected = torch.tensor([[[[0.15, -0.05, -12.0, -4.0], [-0.05, -0.05, 4.0, 12.0]]]])
        sums = interaction.reshape(1, 1, 1, 2, 2, 2).sum(dim=(3, 5))
        torch.testing.assert_close(sums, torch.zeros_like(sums), atol=1e-6, rtol=0)
    else:
        expected = torch.tensor([[[[0.4, 0.2, 4.0, 12.0], [0.2, 0.2, 20.0, 28.0]]]])
    torch.testing.assert_close(interaction, expected)


@pytest.mark.parametrize("mean_center", [False, True])
def test_p3_fusion_shape_and_backward(mean_center):
    fusion = P3MultiplyFusion(4, mean_center=mean_center)
    rgb = torch.randn(2, 4, 6, 10, requires_grad=True)
    ir = torch.randn(2, 4, 3, 5, requires_grad=True)

    output = fusion(rgb, ir)
    assert output.shape == rgb.shape
    output.square().mean().backward()

    for tensor in (rgb, ir, fusion.rgb_project.weight, fusion.ir_project.weight):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
        assert torch.count_nonzero(tensor.grad) > 0
    with pytest.raises(ValueError, match="twice native IR"):
        fusion(rgb, ir[..., :-1])


def test_p3_registered_models_keep_shared_initialization_and_native_ir():
    def build(experiment):
        torch.manual_seed(0)
        config = PROJECT_ROOT / EXPERIMENT_REGISTRY[experiment]["model"]
        return YOLO(str(config)).model.eval()

    with torch.random.fork_rng(devices=[]):
        baseline = build("ratio2_concat")
        multiply = build("ratio2_p3_mul")
        centered = build("ratio2_p3_centered_mul")

    baseline_p3 = baseline.fusion_convs["p3"]
    assert type(baseline_p3) is DirectConcatFusion
    assert not multiply.fusion_convs["p3"].mean_center
    assert centered.fusion_convs["p3"].mean_center
    for name, tensor in multiply.state_dict().items():
        torch.testing.assert_close(tensor, centered.state_dict()[name], atol=0, rtol=0)
    baseline_state = baseline.state_dict()
    for name, tensor in multiply.state_dict().items():
        if name in baseline_state:
            if name == "fusion_convs.p3.project.0.weight":
                tensor = tensor[:, :baseline_state[name].shape[1]]
            torch.testing.assert_close(tensor, baseline_state[name], atol=0, rtol=0)

    for model in (multiply, centered):
        shapes = []
        handle = model.fusion_convs["p3"].register_forward_pre_hook(
            lambda module, inputs: shapes.append(tuple(x.shape[-2:] for x in inputs))
        )
        try:
            with torch.inference_mode():
                model(torch.zeros(1, 6, 480, 640))
        finally:
            handle.remove()
        assert shapes == [((60, 80), (30, 40))]

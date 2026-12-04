"""Check that the opt-in IR gate preserves B at initialization."""

import pytest
import torch

from tools.experiment_registry import EXPERIMENT_REGISTRY
from ultralytics import YOLO
from ultralytics.nn.modules.fusion_i import P3IRSpatialGateFusion


def build(experiment):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        return YOLO(EXPERIMENT_REGISTRY[experiment]["model"]).model.eval()


def test_i_preserves_b_and_changes_only_the_ir_input():
    baseline = build("ratio2_cross_layer_concat")
    candidate = build("ratio2_cross_layer_ir_spatial_gate")
    fusion = candidate.fusion_convs["p3"]
    assert type(fusion) is P3IRSpatialGateFusion

    common = baseline.state_dict()
    state = candidate.state_dict()
    assert set(state) - set(common) == {"fusion_convs.p3.spatial_gate.weight", "fusion_convs.p3.spatial_gate.bias"}
    for name, value in common.items():
        torch.testing.assert_close(state[name], value, atol=0, rtol=0)

    rgb = torch.randn(2, fusion.spatial_gate.in_channels // 2, 5, 9)
    ir = torch.randn(2, fusion.ir_project.in_channels, 5, 9)
    result = fusion(rgb, ir)
    torch.testing.assert_close(result, baseline.fusion_convs["p3"](rgb, ir), atol=0, rtol=0)
    result.square().mean().backward()
    grad = fusion.spatial_gate.weight.grad
    assert torch.isfinite(grad).all() and torch.count_nonzero(grad) > 0

    with torch.no_grad():
        fusion.spatial_gate.bias.fill_(torch.log(torch.tensor(3.0)).item())
        joined = []
        handle = fusion.project.register_forward_pre_hook(lambda module, inputs: joined.append(inputs[0]))
        try:
            fusion(rgb, ir)
        finally:
            handle.remove()
        torch.testing.assert_close(joined[0][:, :rgb.shape[1]], rgb, atol=0, rtol=0)
        torch.testing.assert_close(joined[0][:, rgb.shape[1]:], 1.5 * fusion.ir_project(ir))
    with pytest.raises(ValueError, match="equal grids"):
        fusion(rgb, ir[..., :-1])


def test_i_full_forward_uses_native_ir_p2():
    model = build("ratio2_cross_layer_ir_spatial_gate")
    shapes = []
    handle = model.fusion_convs["p3"].register_forward_pre_hook(
        lambda module, inputs: shapes.append(tuple(tensor.shape[-2:] for tensor in inputs))
    )
    try:
        with torch.inference_mode():
            model(torch.zeros(1, 6, 480, 640))
    finally:
        handle.remove()
    assert shapes == [((60, 80), (60, 80))]

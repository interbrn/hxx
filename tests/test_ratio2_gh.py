"""Targeted regressions for the opt-in Protocol A fusion experiments."""

import pytest
import torch

from tools.experiment_registry import EXPERIMENT_REGISTRY
from ultralytics import YOLO
from ultralytics.nn.modules.fusion_gh import P3HalfCenteredMultiplyFusion, P3IRAlignmentFusion


def build(experiment):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        return YOLO(EXPERIMENT_REGISTRY[experiment]["model"]).model.eval()


def test_g_preserves_ef_initialization_and_half_interaction():
    models = [build(f"ratio2_p3_{mode}mul") for mode in ("", "centered_", "half_centered_")]
    e, f, g = [model.fusion_convs["p3"] for model in models]
    assert type(g) is P3HalfCenteredMultiplyFusion
    for name, tensor in models[2].state_dict().items():
        torch.testing.assert_close(tensor, models[0].state_dict()[name], atol=0, rtol=0)
        torch.testing.assert_close(tensor, models[1].state_dict()[name], atol=0, rtol=0)
    rgb = torch.randn(2, e.rgb_project.in_channels, 6, 10)
    ir = torch.randn(2, e.ir_project.in_channels, 3, 5)
    torch.testing.assert_close(g._interaction(rgb, ir), 0.5 * (e._interaction(rgb, ir) + f._interaction(rgb, ir)))


def test_h_preserves_b_initialization_and_learns_native_grid_offsets():
    b = build("ratio2_cross_layer_concat")
    h = build("ratio2_cross_layer_ir_align")
    fusion = h.fusion_convs["p3"]
    assert type(fusion) is P3IRAlignmentFusion
    for name, tensor in b.state_dict().items():
        torch.testing.assert_close(tensor, h.state_dict()[name], atol=0, rtol=0)

    rgb = torch.randn(2, fusion.offset.in_channels // 2, 5, 9)
    ir = torch.randn(2, fusion.ir_project.in_channels, 5, 9)
    result = fusion(rgb, ir)
    torch.testing.assert_close(result, b.fusion_convs["p3"](rgb, ir), atol=2e-6, rtol=1e-5)
    result.square().mean().backward()
    grad = fusion.offset.weight.grad
    assert torch.isfinite(grad).all() and torch.count_nonzero(grad) > 0
    with pytest.raises(ValueError, match="equal grids"):
        fusion(rgb, ir[..., :-1])

    # Positive x samples from the right, independently of the y coordinate.
    ramp = torch.arange(9, dtype=torch.float32).reshape(1, 1, 1, 9).expand(1, 1, 5, 9)
    offsets = torch.zeros(1, 2, 5, 9)
    offsets[:, 0] = torch.atanh(torch.tensor(0.5))
    torch.testing.assert_close(fusion._sample_ir(ramp, offsets)[..., :-1], ramp[..., :-1] + 0.5)


def test_h_zero_offset_is_identity_under_autocast():
    fusion = P3IRAlignmentFusion(4, 2)
    checkerboard = (torch.arange(60)[:, None] + torch.arange(80)[None, :]).remainder(2)
    ir = checkerboard.to(torch.bfloat16)[None, None].expand(2, 4, -1, -1)
    offsets = torch.zeros(2, 2, 60, 80, dtype=torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        aligned = fusion._sample_ir(ir, offsets)
    assert aligned.dtype == ir.dtype
    torch.testing.assert_close(aligned, ir, atol=1e-5, rtol=0)


@pytest.mark.parametrize(("experiment", "ir_hw"), [
    ("ratio2_p3_half_centered_mul", (30, 40)),
    ("ratio2_cross_layer_ir_align", (60, 80)),
])
def test_gh_full_forward_uses_expected_p3_inputs(experiment, ir_hw):
    model = build(experiment)
    shapes = []
    handle = model.fusion_convs["p3"].register_forward_pre_hook(
        lambda module, inputs: shapes.append(tuple(tensor.shape[-2:] for tensor in inputs))
    )
    try:
        with torch.inference_mode():
            model(torch.zeros(1, 6, 480, 640))
    finally:
        handle.remove()
    assert shapes == [((60, 80), ir_hw)]

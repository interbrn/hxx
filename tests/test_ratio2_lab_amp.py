"""Regression for fixed/dynamic cross-layer mixing under mixed precision."""

import pytest
import torch

from tools.ratio2_lab.fusion import StageMix


@pytest.mark.parametrize("dynamic", (False, True))
def test_promoted_interpolation_branch_with_half_model(dynamic):
    module = StageMix(4, 8, dynamic).half()
    rgb = torch.randn(1, 4, 6, 8).half()
    shallow = torch.randn(1, 4, 6, 8).half()
    deep = torch.randn(1, 8, 3, 4).half()
    # Reproduce an FP32 branch alongside an FP16 native branch.
    with module.project.register_forward_hook(lambda _module, _inputs, output: output.float()):
        with torch.no_grad():
            output = module(rgb, shallow, deep)
    assert output.dtype == shallow.dtype
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("dynamic", (False, True))
def test_cpu_autocast_mix_backward(dynamic):
    module = StageMix(4, 8, dynamic)
    rgb = torch.randn(2, 4, 6, 8, dtype=torch.bfloat16, requires_grad=True)
    shallow = torch.randn_like(rgb, requires_grad=True)
    deep = torch.randn(2, 8, 3, 4, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = module(rgb, shallow, deep)
        loss = output.float().square().mean()
    loss.backward()
    assert output.dtype == shallow.dtype
    assert module.project.weight.grad is not None
    assert torch.isfinite(module.project.weight.grad).all()
    if dynamic:
        assert module.selector.weight.grad is not None
        assert torch.isfinite(module.selector.weight.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA autocast")
@pytest.mark.parametrize("dynamic", (False, True))
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_cuda_autocast_mix_backward(dynamic, dtype):
    module = StageMix(8, 16, dynamic).cuda()
    rgb = torch.randn(2, 8, 30, 40, device="cuda", dtype=dtype, requires_grad=True)
    shallow = torch.randn_like(rgb, requires_grad=True)
    deep = torch.randn(2, 16, 15, 20, device="cuda", requires_grad=True)
    with torch.autocast("cuda", dtype=dtype):
        output = module(rgb, shallow, deep)
        loss = output.float().square().mean()
    loss.backward()
    torch.cuda.synchronize()
    assert output.dtype == shallow.dtype and torch.isfinite(output).all()
    assert torch.isfinite(module.project.weight.grad).all()
    if dynamic:
        assert torch.isfinite(module.selector.weight.grad).all()

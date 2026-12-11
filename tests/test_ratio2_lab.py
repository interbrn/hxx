"""Regression coverage for the independent fusion/diagnostic experiments."""

from copy import deepcopy
from types import SimpleNamespace

import torch

from tools.ratio2_lab.catalog import EXP, FACTORIAL
from tools.ratio2_lab.fusion import StageAlign, StageMix, translate_grid
from tools.ratio2_lab.model import LabDetector
from tools.ratio2_lab.probe import coarse, grid_mask, shift_ir
from ultralytics.nn.tasks import DualStreamDetectionModel
from ultralytics.utils import yaml_load


P24 = "configs/yolov8n_dual_cross_layer_p24_ratio2.yaml"


def new_models(*options):
    config = yaml_load(P24)
    torch.set_num_threads(2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        original = DualStreamDetectionModel(deepcopy(config), ch=6, nc=2, verbose=False)
    experiments = []
    for variant in options:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1)
            model = LabDetector({**deepcopy(config), "ratio2_lab": variant}, ch=6, nc=2, verbose=False)
        missing, unexpected = model.load_state_dict(original.state_dict(), strict=False)
        assert not unexpected
        assert all(key.startswith("lab_") for key in missing)
        experiments.append(model)
    return original, experiments


def test_catalog_covers_all_numbered_groups_and_full_factorial():
    assert [record.number for record in EXP] == list(range(1, 54))
    assert len({record.name for record in EXP}) == 53
    assert len(FACTORIAL) == 16


def test_add_and_multiply_have_the_same_tensors_and_identity_start():
    original, (mul, add, peak, gate) = new_models(
        {"interaction": {"p3": "multiply"}},
        {"interaction": {"p3": "add"}},
        {"peak": {"stage": "p2", "mode": "max", "local": False}},
        {"gate": "p4"},
    )
    x = torch.rand(1, 6, 128, 160)
    torch.testing.assert_close(mul.state_dict(), add.state_dict())
    with torch.no_grad():
        expected = original.eval()(x)[0]
        for variant in (mul, add, peak, gate):
            torch.testing.assert_close(variant.eval()(x)[0], expected)
    # A zero-start residual must still be trainable.
    branch = mul.lab_interactions["p3"]
    out = branch(torch.rand(1, branch.rgb.in_channels, 8, 10), torch.rand(1, branch.ir.in_channels, 8, 10))
    out.sum().backward()
    assert branch.out.weight.grad.abs().sum() > 0


def test_alignment_coordinate_direction_and_dynamic_mix_start():
    ramp = torch.arange(20.0).reshape(1, 1, 4, 5)
    offset = torch.zeros(1, 2, 4, 5)
    offset[:, 0].fill_(1)
    displaced = translate_grid(ramp, offset)
    torch.testing.assert_close(displaced[..., :-1], ramp[..., 1:])
    torch.testing.assert_close(displaced[..., -1], ramp[..., -1])
    aligned = StageAlign(1, gated=True)
    torch.testing.assert_close(aligned(ramp, ramp), ramp, atol=3e-6, rtol=3e-6)
    fixed, dynamic = StageMix(4, 8, False), StageMix(4, 8, True)
    dynamic.project.load_state_dict(fixed.project.state_dict())
    r, near, far = torch.rand(1, 4, 8, 10), torch.rand(1, 4, 8, 10), torch.rand(1, 8, 4, 5)
    torch.testing.assert_close(fixed(r, near, far), dynamic(r, near, far))


def test_local_peak_does_not_propagate_to_deeper_ir():
    _, (model,) = new_models({"peak": {"stage": "p3", "mode": "max", "local": True}})
    model.eval()
    rgb, ir = torch.rand(1, 3, 128, 160), torch.rand(1, 3, 64, 80)
    with torch.no_grad():
        _, before = model._forward_both_backbones(rgb, ir)
        torch.testing.assert_close(before["p3_local"], before["p3"])
        model.lab_peak.project.weight.fill_(0.05)
        _, after = model._forward_both_backbones(rgb, ir)
    assert not torch.equal(before["p3_local"], after["p3_local"])
    for key in ("p1", "p2", "p3", "p4", "p5"):
        torch.testing.assert_close(before[key], after[key])
    assert model.fuse(verbose=False) is model


def test_fine_grid_shift_packing_and_region_moments():
    image = torch.rand(1, 6, 16, 20)
    shifted = shift_ir(image, dx=1, dy=-1)
    torch.testing.assert_close(shifted[:, 3:], image[:, 3:])
    native = torch.nn.functional.avg_pool2d(image[:, :3], 2)
    target = torch.nn.functional.avg_pool2d(shifted[:, :3], 2)
    torch.testing.assert_close(native[..., 1:, :-1], target[..., :-1, 1:])
    assert not grid_mask(torch.empty(0, 4), 4, 5).any()
    x = torch.rand(1, 3, 10, 12)
    adjusted = coarse(x, match_moments=True)
    torch.testing.assert_close(x.mean((-2, -1)), adjusted.mean((-2, -1)))
    torch.testing.assert_close(x.std((-2, -1)), adjusted.std((-2, -1)))


def test_small_fire_loss_changes_only_ciou_component():
    _, (baseline, focused) = new_models({}, {"small_box": True})
    for model in (baseline, focused):
        model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    batch = {
        "img": torch.rand(2, 6, 128, 160),
        "batch_idx": torch.tensor([0, 1]),
        "cls": torch.tensor([[0.0], [1.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.16, 0.16], [0.5, 0.5, 0.16, 0.16]]),
    }
    preds = baseline.train()(batch["img"])
    normal_loss, normal_items = baseline.loss(batch, preds)
    weighted_loss, weighted_items = focused.loss(batch, preds)
    assert torch.isfinite(weighted_loss) and weighted_loss > normal_loss
    assert weighted_items[0] > normal_items[0]
    torch.testing.assert_close(normal_items[1:], weighted_items[1:])
    weighted_loss.backward()
    assert baseline.head[-1].cv2[0][-1].weight.grad is not None

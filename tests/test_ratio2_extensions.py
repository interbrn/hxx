"""Routing, initialization and gradient regressions for opt-in variants."""

from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from tools.ratio2_ab_diagnostics import PROJECTION_KEY, shared_init_digest, verify_training_initialization
from tools.run_ratio2_extensions import (
    BASELINE_BY_GROUP,
    EXPERIMENTS,
    L_GROUPS,
    REFERENCE_EXPERIMENTS,
    build_model,
    initialize_candidate,
    sha256,
    snapshot_verified_data,
    training_environment,
    verify_data_contract,
)
from ultralytics.nn.modules.fusion_ratio2_extensions import (
    CrossLayerP3ProductFusion,
    IRP2AverageResidual,
    IRP2PeakResidual,
    P3IRGatedAlignmentFusion,
)


@pytest.mark.parametrize("group", tuple(EXPERIMENTS))
def test_variant_initialization_and_full_forward(group):
    parent = REFERENCE_EXPERIMENTS[BASELINE_BY_GROUP.get(group, "B")]
    initial = build_model(parent, 0).eval()
    model = initialize_candidate(group, initial.state_dict(), 0).eval()

    routes = {}
    native_features = {}
    with ExitStack() as hooks:
        for index, stage in ((0, "p1"), (2, "p2"), (4, "p3"), (6, "p4")):
            hooks.enter_context(model.backbone_ir[index].register_forward_hook(
                lambda module, inputs, output, stage=stage: native_features.update({stage: output})
            ))
        for stage in ("p2", "p3", "p4", "p5"):
            hooks.enter_context(model.fusion_convs[stage].register_forward_pre_hook(
                lambda module, inputs, stage=stage: routes.update({stage: inputs})
            ))
        image = torch.randn(1, 6, 480, 640)
        with torch.inference_mode():
            output, scales = model(image)
            expected = initial(image)[0]

    assert [tuple(scale.shape[-2:]) for scale in scales] == [(120, 160), (60, 80), (30, 40), (15, 20)]
    assert torch.isfinite(output).all()
    if group == "B_peak_P3":
        raw, enhanced = native_features["p2"].chunk(2, dim=0)
        torch.testing.assert_close(routes["p3"][1], enhanced)
        torch.testing.assert_close(raw, enhanced)
    elif group == "P2P4_E":
        assert routes["p3"][1] is native_features["p3"]
        assert routes["p2"][1] is native_features["p1"]
        assert routes["p4"][1] is native_features["p3"]
        assert not model.fusion_convs["p3"].mean_center
    else:
        assert routes["p3"][1] is native_features["p2"]
    if group in L_GROUPS:
        assert len(model.backbone_ir) == 7
        assert routes["p5"][1] is native_features["p4"]
    if group in ("B_G", "B_mul"):
        assert routes["p3"][2] is native_features["p3" if group == "B_G" else "p2"]
    if group == "B_P2cross":
        assert routes["p2"][1] is native_features["p1"]
        assert routes["p2"][1].shape[-2:] == (120, 160)
    elif group == "P2P4_E":
        baseline_projection = initial.fusion_convs["p3"].project[0].weight
        expanded_projection = model.fusion_convs["p3"].project[0].weight
        width = baseline_projection.shape[1]
        torch.testing.assert_close(expanded_projection[:, :width], baseline_projection, atol=0, rtol=0)
        with torch.inference_mode():
            expanded_projection[:, width:].zero_()
            output_without_product = model(image)[0]
        torch.testing.assert_close(output_without_product, expected, atol=1e-5, rtol=1e-5)
    else:
        torch.testing.assert_close(output, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("group", ("B_G", "B_mul"))
def test_product_residual_learns_from_zero_output_projection(group):
    model = build_model(EXPERIMENTS[group], 0)
    fusion = model.fusion_convs["p3"]
    rgb = torch.randn(2, fusion.product_rgb.in_channels, 8, 12)
    ir_p2 = torch.randn(2, fusion.ir_project.in_channels, 8, 12)
    product_grid = (4, 6) if group == "B_G" else (8, 12)
    ir_product = torch.randn(2, fusion.product_ir.in_channels, *product_grid)
    assert torch.count_nonzero(fusion.product_out.weight) == 0

    with torch.no_grad():
        rgb_projected = fusion.product_rgb(rgb).tanh()
        ir_projected = fusion.product_ir(ir_product).tanh()
        if group == "B_G":
            tile_mean = torch.nn.functional.avg_pool2d(rgb_projected, 2, 2).repeat_interleave(2, -2).repeat_interleave(2, -1)
            ir_projected = ir_projected.repeat_interleave(2, -2).repeat_interleave(2, -1)
            rgb_projected = rgb_projected - 0.5 * tile_mean
        torch.testing.assert_close(fusion._product(rgb, ir_product), rgb_projected * ir_projected)

    fusion(rgb, ir_p2, ir_product).square().mean().backward()
    gradient = fusion.product_out.weight.grad
    assert torch.isfinite(gradient).all() and torch.count_nonzero(gradient) > 0


@pytest.mark.parametrize("stage", ("p2", "p3"))
def test_large_half_precision_product_does_not_poison_the_main_path(stage):
    fusion = CrossLayerP3ProductFusion(1, 1, 1, stage).eval()
    rgb = torch.full((1, 1, 4, 4), 512.0)
    ir = rgb if stage == "p2" else rgb[:, :, ::2, ::2]
    with torch.autocast("cpu", dtype=torch.float16), torch.no_grad():
        fusion.product_rgb.weight.fill_(1)
        fusion.product_ir.weight.fill_(1)
        assert torch.isfinite(fusion(rgb, rgb, ir)).all()


def test_peak_residual_is_centered_on_the_stride_two_grid():
    residual = IRP2PeakResidual(1, 1)
    features = torch.zeros(4, 1, 7, 7)
    for index, (row, col) in enumerate(((1, 2), (3, 2), (2, 1), (2, 3))):
        features[index, 0, row, col] = 1
    with torch.no_grad():
        residual.project.weight.fill_(1)
        torch.testing.assert_close(residual(features)[:, 0, 1, 1], torch.ones(4))


def test_peak_residual_keeps_odd_grid_size_and_learns():
    residual = IRP2PeakResidual(3, 5)
    features = torch.randn(2, 3, 7, 9)
    output = residual(features)
    assert output.shape == (2, 5, 4, 5)
    assert torch.count_nonzero(output) == 0
    output.sum().backward()
    assert torch.count_nonzero(residual.project.weight.grad) > 0


def test_average_residual_matches_peak_grid_and_projection():
    average = IRP2AverageResidual(1, 1)
    peak = IRP2PeakResidual(1, 1)
    assert average.project.weight.shape == peak.project.weight.shape
    assert torch.count_nonzero(average.project.weight) == 0

    features = torch.zeros(1, 1, 7, 9)
    features[..., 0, 0] = 1
    features[..., 2, 2] = 1
    output = average(features)
    assert output.shape == peak(features).shape == (1, 1, 4, 5)
    assert torch.count_nonzero(output) == 0
    output.sum().backward()
    assert torch.count_nonzero(average.project.weight.grad) > 0

    with torch.no_grad():
        average.project.weight.fill_(1)
        peak.project.weight.fill_(1)
        torch.testing.assert_close(average(features)[0, 0, (0, 1), (0, 1)], torch.tensor([1 / 4, 1 / 9]))
        torch.testing.assert_close(peak(features)[0, 0, (0, 1), (0, 1)], torch.ones(2))


@pytest.mark.parametrize("training", (False, True))
def test_p3_peak_matches_shared_peak_and_raw_routes(training):
    baseline = build_model("ratio2_cross_layer_concat", 0).train(training)
    # Exercise copying the archived running statistics, as well as default-zero startup.
    baseline.backbone_ir[2].cv1.bn.running_mean.fill_(0.2)
    full_peak = initialize_candidate("B_peak", baseline.state_dict(), 0).train(training)
    p3_peak = initialize_candidate("B_peak_P3", baseline.state_dict(), 0).train(training)
    fusion = p3_peak.fusion_convs["p3"]
    bn = p3_peak.backbone_ir[2].cv1.bn
    torch.testing.assert_close(bn.peak_running_mean, baseline.backbone_ir[2].cv1.bn.running_mean)
    with torch.no_grad():
        fusion.peak.project.weight.normal_(0, 0.1)
        full_peak.ir_p2_peak.project.weight.copy_(fusion.peak.project.weight)
        rgb, ir = torch.rand(2, 3, 128, 160), torch.rand(2, 3, 64, 80)
        _, raw_ir = baseline._forward_both_backbones(rgb, ir)
        _, shared_peak_ir = full_peak._forward_both_backbones(rgb, ir)
        _, p3_ir = p3_peak._forward_both_backbones(rgb, ir)

    for stage, features in raw_ir.items():
        torch.testing.assert_close(p3_ir[stage], features, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(p3_ir[fusion.ir_stage], shared_peak_ir["p2"], rtol=1e-5, atol=1e-5)
    assert not torch.equal(p3_ir[fusion.ir_stage], raw_ir["p2"])
    torch.testing.assert_close(bn.running_mean, baseline.backbone_ir[2].cv1.bn.running_mean)
    torch.testing.assert_close(bn.peak_running_mean, full_peak.backbone_ir[2].cv1.bn.running_mean)
    assert bn.num_batches_tracked == baseline.backbone_ir[2].cv1.bn.num_batches_tracked
    assert bn.peak_num_batches_tracked == full_peak.backbone_ir[2].cv1.bn.num_batches_tracked


def test_complete_startup_digest_rejects_modified_p3_projection(tmp_path):
    model = build_model(EXPERIMENTS["B_avg"], 0)
    trainer = SimpleNamespace(model=model, save_dir=tmp_path)
    expected = shared_init_digest(model, include_projection=True)
    legacy = shared_init_digest(model)
    verify_training_initialization(trainer, expected, include_projection=True)

    with torch.no_grad():
        model.get_parameter(PROJECTION_KEY).view(-1)[0].add_(1)
    assert shared_init_digest(model) == legacy
    with pytest.raises(RuntimeError, match="共享初始权重校验失败"):
        verify_training_initialization(trainer, expected, include_projection=True)


def test_gated_alignment_endpoints_and_autocast():
    fusion = P3IRGatedAlignmentFusion(4, 2).eval()
    rgb = torch.randn(2, 4, 7, 9)
    ir = torch.randn(2, 2, 7, 9)
    with torch.autocast("cpu", dtype=torch.bfloat16), torch.no_grad():
        torch.testing.assert_close(fusion(rgb, ir), fusion.project(torch.cat((rgb, fusion.ir_project(ir)), dim=1)))

    with torch.no_grad():
        projected = fusion.ir_project(ir)
        baseline = fusion.project(torch.cat((rgb, projected), dim=1))
        fusion.offset.bias[0] = 0.7
        aligned = fusion._sample_ir(projected, fusion.offset(torch.cat((rgb, projected), dim=1)))
        fusion.alignment_gate.bias.fill_(-100)
        torch.testing.assert_close(fusion(rgb, ir), baseline)
        fusion.alignment_gate.bias.fill_(100)
        torch.testing.assert_close(fusion(rgb, ir), fusion.project(torch.cat((rgb, aligned), dim=1)))
        fusion.alignment_gate.bias.zero_()

    fusion(rgb, ir).square().mean().backward()
    correction_gradient = fusion.alignment_gate.weight.grad[:, -rgb.shape[1]:]
    assert torch.isfinite(correction_gradient).all() and torch.count_nonzero(correction_gradient) > 0


def test_data_contract_rejects_label_and_modality_drift():
    archived = {"names": {"0": "fire", "1": "person"}, "thermal_dir": "IR", "label_dir": "labels_fire_person"}
    config = {**archived, "names": {0: "fire", 1: "person"}}
    verify_data_contract(config, archived)
    with pytest.raises(ValueError, match="names, thermal_dir"):
        verify_data_contract({**config, "names": {0: "person", 1: "fire"}, "thermal_dir": "RGB"}, archived)


def test_snapshot_rejects_a_changed_split(tmp_path):
    lists = {split: tmp_path / f"{split}.txt" for split in ("train", "val")}
    for split, path in lists.items():
        path.write_text(f"{split}/sample.jpg\n", encoding="utf-8")
    digests = {f"{split}_list_sha256": sha256(path) for split, path in lists.items()}
    lists["val"].write_text("val/other.jpg\n", encoding="utf-8")
    with pytest.raises(ValueError, match="val split changed"):
        snapshot_verified_data({split: str(path) for split, path in lists.items()}, tmp_path, "B_G", digests)


def test_busy_gpu_is_rejected_without_explicit_sharing(monkeypatch):
    gpu_uuid = "GPU-00000000-0000-0000-0000-000000000001"
    monkeypatch.setattr("subprocess.check_output", lambda *args, **kwargs: f"{gpu_uuid}, 42\n")
    with pytest.raises(ValueError, match="GPU is busy"):
        training_environment(gpu_uuid)

"""Forward and recipe checks only. No training, downloads or private dataset required."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

import train
from tools.experiment_registry import EXPERIMENT_REGISTRY, TEMPORAL_EXPERIMENTS
from tools.validate_project import selected_experiments
from ultralytics.cfg import get_cfg
from ultralytics.models.yolo.detect.train import DetectionTrainer, initialize_protocol_a_backbones
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.nn.tasks import DetectionModel, DualStreamDetectionModel

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", autouse=True)
def use_cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_temporal_matrix_and_recipe(monkeypatch, capsys):
    assert selected_experiments(["temporal"]) == [
        "temporal_ir", "temporal_rgb", "temporal_feature_up", "temporal_cross_all", "temporal_input_up"
    ]
    for group in TEMPORAL_EXPERIMENTS:
        monkeypatch.setattr(sys, "argv", [
            "train.py", "--profile", "server_full", "--experiment", group,
            "--data-root", str(ROOT), "--dry-run",
        ])
        train.main()
        args = json.loads(capsys.readouterr().out)
        data = train.yaml_load(args["data"])
        assert args["names"] == {"0": "fire", "1": "person"}
        assert data["label_dir"] == "labels_fire_person"
        assert all(data[k] == f"splits/rgbt3m_temporal/{k}.txt" for k in ("train", "val", "test"))
        assert args["name"] == f"{group}_server_full"
        assert args["resolution_ratio"] == 2
        assert args["degrees"] == args["perspective"] == args["shear"] == 0
        assert args["epochs"] == 100 and args["mosaic"] == 1 and args["no_aux"]
        assert not args["test_after_train"]
        assert args["selection_metric"] == "metrics/mAP50-95(B)"
        assert args["upsample_ir_input"] == (group == "temporal_input_up")
        assert args["cross_layer_stages"] == (["p2", "p3", "p4", "p5"] if group == "temporal_cross_all" else [])


@pytest.mark.parametrize("group", TEMPORAL_EXPERIMENTS)
def test_temporal_model_inputs_and_fusion(group):
    spec = EXPERIMENT_REGISTRY[group]
    data = train.yaml_load(str(ROOT / spec["full_data"]))
    model = train.YOLO(str(ROOT / spec["model"])).model.eval()
    cfg = get_cfg(overrides={"half": False})
    model.args = cfg
    # Stand-in for the COCO checkpoint. Strict backbone transfer checks every layer including SPPF.
    coco = DetectionModel("yolov8n.yaml", verbose=False)
    initialize_protocol_a_backbones(model, coco)
    is_single = group in ("temporal_ir", "temporal_rgb")
    assert isinstance(model, DualStreamDetectionModel) == (not is_single)
    assert model.stride.tolist() == [4, 8, 16, 32]
    if is_single:
        torch.testing.assert_close(model.model[:10].state_dict(), coco.model[:10].state_dict())
    else:
        for stream in (model.backbone_rgb, model.backbone_ir):
            torch.testing.assert_close(stream.state_dict(), coco.model[:9].state_dict())

    pixels = torch.randint(0, 256, (1, 6, 480, 640), dtype=torch.uint8)
    batch = dict(img=pixels, batch_idx=torch.tensor([0]), cls=torch.tensor([[1.]]),
                 bboxes=torch.tensor([[0.5, 0.5, 0.5, 0.5]]), ori_shape=((480, 640),),
                 ratio_pad=(((1., 1.), (0., 0.)),))
    validator = SimpleNamespace(data=data, args=cfg, device="cpu")
    trainer = SimpleNamespace(data=data, args=cfg, device="cpu", epoch=0, start_epoch=0,
                              _debug_rgb_saved=True, _debug_ir_saved=True)
    processed = DetectionValidator.preprocess(validator, batch.copy())
    x = processed["img"]
    torch.testing.assert_close(x, DetectionTrainer.preprocess_batch(trainer, batch.copy())["img"])
    labels = DetectionValidator._prepare_batch(validator, 0, processed)
    torch.testing.assert_close(labels["bbox"], torch.tensor([[160., 120., 480., 360.]]))
    rgb = pixels[:, 3:].float() / 255
    ir = F.interpolate(pixels[:, :3].float() / 255, scale_factor=.5, mode="area")
    seen = {}
    hooks = []

    def observe(key, layer, *, output=False):
        def record(module, args, result):
            seen[key] = result if output else args
        hooks.append(layer.register_forward_hook(record))

    if is_single:
        observe("single", model.model[0])
    else:
        observe("rgb", model.backbone_rgb[0])
        observe("ir", model.backbone_ir[0])
        for i in (0, 2, 4, 6, 8):
            observe(f"ir{i}", model.backbone_ir[i], output=True)
        for stage, fusion in model.fusion_convs.items():
            observe(stage, fusion)
    try:
        with torch.inference_mode():
            preds = model(x)
            assert preds[0].shape == (1, 6, 6380 if group == "temporal_ir" else 25500)
            assert torch.isfinite(preds[0]).all()
            loss, items = model.loss(processed, preds)
            assert torch.isfinite(loss).all() and len(items) == (3 if is_single else 5)
    finally:
        for hook in hooks:
            hook.remove()

    if is_single:
        torch.testing.assert_close(seen["single"][0], ir if group == "temporal_ir" else rgb)
        return
    torch.testing.assert_close(seen["rgb"][0], rgb)
    input_up = group == "temporal_input_up"
    ir_input = F.interpolate(ir, size=(480, 640), mode="bilinear", align_corners=False) if input_up else ir
    torch.testing.assert_close(seen["ir"][0], ir_input)
    for level in range(2, 6):
        a, b = seen[f"p{level}"]
        assert a.shape[-2:] == b.shape[-2:] == (480 // 2**level, 640 // 2**level)
        index = 2 * (level - 1)
        if group == "temporal_cross_all":
            assert b is seen[f"ir{index - 2}"]
        elif input_up:
            assert b is seen[f"ir{index}"]
        else:
            expected = F.interpolate(seen[f"ir{index}"], size=a.shape[-2:], mode="bilinear", align_corners=False)
            torch.testing.assert_close(b, expected)


def test_original_cross_layer_config_keeps_p3_only():
    model = train.YOLO(str(ROOT / EXPERIMENT_REGISTRY["ratio2_cross_layer_concat"]["model"])).model
    assert {k: f.ir_stage for k, f in model.fusion_convs.items() if hasattr(f, "ir_stage")} == {"p3": "p2"}

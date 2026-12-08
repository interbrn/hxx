"""Check each opt-in stage layout against its declared comparison."""

from contextlib import ExitStack
from itertools import combinations

import pytest
import torch

from tools.experiment_registry import RATIO2_STAGE_ABLATIONS
from tools.ratio2_ab_diagnostics import PROJECTION_KEY
from tools.run_ratio2_extensions import TRAINING_EXPERIMENTS, build_model, initialize_candidate
from ultralytics.nn.modules.cross_resolution import DirectConcatFusion
from ultralytics.nn.tasks import DualStreamDetectionModel


IR_SOURCES = {"p2": "p1", "p3": "p2", "p4": "p3", "p5": "p4"}
OLD_LAYOUTS = {"A": (), "J": ("p3", "p4", "p5"), "K": ("p3", "p4"), "L": ("p3", "p5")}


def test_new_and_existing_groups_cover_all_sixteen_stage_layouts_once():
    existing = [*OLD_LAYOUTS.values(), ("p3",), ("p2", "p3")]
    new = [stages for _, stages in RATIO2_STAGE_ABLATIONS.values()]
    expected = {layout for count in range(5) for layout in combinations(IR_SOURCES, count)}
    assert len(existing + new) == len(expected)
    assert set(existing + new) == expected


@pytest.fixture(scope="module")
def baseline_state():
    return build_model("ratio2_cross_layer_concat", 0).state_dict()


@pytest.mark.parametrize("group", RATIO2_STAGE_ABLATIONS)
def test_exact_stage_routes_and_shared_weights(group, baseline_state):
    parent, stages = RATIO2_STAGE_ABLATIONS[group]
    parent_stages = OLD_LAYOUTS[parent] if parent in OLD_LAYOUTS else RATIO2_STAGE_ABLATIONS[parent][1]
    assert len(set(stages) ^ set(parent_stages)) == 1

    model = initialize_candidate(group, baseline_state, 0).eval()
    state = model.state_dict()
    assert all(torch.equal(state[key], baseline_state[key]) for key in state.keys() & baseline_state.keys())
    assert (PROJECTION_KEY in state) == ("p3" in stages)
    assert len(model.backbone_ir) == (7 if "p5" in stages else 9)

    features = {}
    inputs = {}
    with ExitStack() as hooks:
        ir_indexes = {"p1": model.IR_P1_LAYER, **model.FUSION_LAYER_INDICES}
        for stage, index in ir_indexes.items():
            if index < len(model.backbone_ir):
                hooks.enter_context(model.backbone_ir[index].register_forward_hook(
                    lambda module, args, output, stage=stage: features.update({stage: output})
                ))
        for stage, fusion in model.fusion_convs.items():
            hooks.enter_context(fusion.register_forward_pre_hook(
                lambda module, args, stage=stage: inputs.update({stage: args})
            ))
        with torch.inference_mode():
            prediction, maps = model(torch.rand(1, 6, 480, 640))

    assert torch.isfinite(prediction).all()
    assert [tuple(scale.shape[-2:]) for scale in maps] == [(120, 160), (60, 80), (30, 40), (15, 20)]
    for stage, fusion in model.fusion_convs.items():
        rgb, ir = inputs[stage]
        assert rgb.shape[-2:] == ir.shape[-2:]
        if stage in stages:
            assert fusion.ir_stage == IR_SOURCES[stage]
            assert ir is features[IR_SOURCES[stage]]
        else:
            assert type(fusion) is DirectConcatFusion
            expected = torch.nn.functional.interpolate(
                features[stage], size=rgb.shape[-2:], mode="bilinear", align_corners=False
            )
            torch.testing.assert_close(ir, expected)


@pytest.mark.parametrize("bad_stages", ([], ["p5", "p5"], ["p1"], [["p4"]]))
def test_stage_config_rejects_incorrect_layouts(bad_stages):
    base = build_model(TRAINING_EXPERIMENTS["A_P5cross"], 0)
    config = {**base.yaml, "cross_layer_stages": bad_stages}
    with pytest.raises(ValueError, match="requires distinct stages"):
        DualStreamDetectionModel(config, verbose=False)

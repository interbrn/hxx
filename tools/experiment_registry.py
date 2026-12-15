"""Central registry for the reproducible experiment matrix."""

CORE_EXPERIMENTS = (
    "rgb",
    "ir",
    "ratio1_concat",
    "ratio2_concat",
    "ratio2_simple",
    "ratio2_adapter",
    "ratio2_gated",
)

OPTIONAL_EXPERIMENTS = (
    "ratio1_gated",
    "hierafire",
    "ratio2_cross_layer_concat",
    "ratio2_cross_layer_concat_blur",
    "ratio2_p3_mul",
    "ratio2_p3_centered_mul",
)

ALL_EXPERIMENTS = CORE_EXPERIMENTS + OPTIONAL_EXPERIMENTS

# Opt-in layouts. The parent is a structural comparison, independent of the training order.
RATIO2_STAGE_ABLATIONS = {
    "A_P5cross": ("A", ('p5',)),
    "A_P2cross": ("A", ('p2',)),
    "L_P2cross": ("L", ('p2', 'p3', 'p5')),
    "P2P5_cross": ("A_P5cross", ('p2', 'p5')),
    "A_P4cross": ("A", ('p4',)),
    "J_P3same": ("J", ('p4', 'p5')),
    "P2P4_cross": ("A_P2cross", ('p2', 'p4')),
    "K_P2cross": ("K", ('p2', 'p3', 'p4')),
    "P2P4P5_cross": ("P2P5_cross", ('p2', 'p4', 'p5')),
    "J_P2cross": ("J", ('p2', 'p3', 'p4', 'p5')),
}


def ratio2_stage_experiment(stages):
    return "ratio2_cross_layer_p" + "".join(stage[1:] for stage in stages)


EXPERIMENT_REGISTRY = {
    **{
        ratio2_stage_experiment(stages): {
            "tag": group,
            "local_data": "configs/rgbt3m_ratio2_grouped_micro.yaml",
            "smoke_data": "configs/rgbt3m_ratio2_grouped_smoke.yaml",
            "full_data": "configs/rgbt3m_ratio2_protocol_a.yaml",
            "model": f"configs/yolov8n_dual_{ratio2_stage_experiment(stages).removeprefix('ratio2_')}_ratio2.yaml",
            "test_after_train": False,
        }
        for group, (_, stages) in RATIO2_STAGE_ABLATIONS.items()
    },
    "rgb": {
        "tag": "rgb",
        "local_data": "configs/rgbt3m_grouped_rgb_micro.yaml",
        "smoke_data": "configs/rgbt3m_grouped_rgb_smoke.yaml",
        "full_data": "configs/rgbt3m_grouped_rgb.yaml",
        "model": "configs/yolov8n_dual_concat.yaml",
    },
    "ir": {
        "tag": "ir",
        "local_data": "configs/rgbt3m_grouped_ir_micro.yaml",
        "smoke_data": "configs/rgbt3m_grouped_ir_smoke.yaml",
        "full_data": "configs/rgbt3m_grouped_ir.yaml",
        "model": "configs/yolov8n_dual_concat.yaml",
    },
    "ratio1_concat": {
        "tag": "ratio1_concat",
        "local_data": "configs/rgbt3m_grouped_ratio1_micro.yaml",
        "smoke_data": "configs/rgbt3m_grouped_ratio1_smoke.yaml",
        "full_data": "configs/rgbt3m_grouped_ratio1.yaml",
        "model": "configs/yolov8n_dual_concat.yaml",
    },
    "ratio1_gated": {
        "tag": "ratio1_gated",
        "local_data": "configs/rgbt3m_grouped_ratio1_micro.yaml",
        "smoke_data": "configs/rgbt3m_grouped_ratio1_smoke.yaml",
        "full_data": "configs/rgbt3m_grouped_ratio1.yaml",
        "model": "configs/hierafire_gated.yaml",
    },
    "ratio2_concat": {
        "tag": "ratio2_concat",
        "local_data": "configs/rgbt3m_ratio2_grouped_micro.yaml",
        "smoke_data": "configs/rgbt3m_ratio2_grouped_smoke.yaml",
        "full_data": "configs/rgbt3m_ratio2_grouped.yaml",
        "model": "configs/yolov8n_dual_concat_ratio2.yaml",
    },
    "ratio2_cross_layer_concat": {
        "tag": "ratio2_cross_layer_concat",
        "local_data": "configs/rgbt3m_ratio2_grouped_micro.yaml",
        "smoke_data": "configs/rgbt3m_ratio2_grouped_smoke.yaml",
        "full_data": "configs/rgbt3m_ratio2_grouped.yaml",
        "model": "configs/yolov8n_dual_cross_layer_concat_ratio2.yaml",
    },
    "ratio2_cross_layer_concat_blur": {
        "tag": "ratio2_cross_layer_concat_blur",
        "local_data": "configs/rgbt3m_ratio2_grouped_micro.yaml",
        "smoke_data": "configs/rgbt3m_ratio2_grouped_smoke.yaml",
        "full_data": "configs/rgbt3m_ratio2_grouped.yaml",
        "model": "configs/yolov8n_dual_cross_layer_concat_blur_ratio2.yaml",
    },
    "ratio2_cross_layer_p24_mul": {
        "tag": "P2P4_E",
        "local_data": "configs/rgbt3m_ratio2_grouped_micro.yaml",
        "smoke_data": "configs/rgbt3m_ratio2_grouped_smoke.yaml",
        "full_data": "configs/rgbt3m_ratio2_protocol_a.yaml",
        "model": "configs/yolov8n_dual_cross_layer_p24_mul_ratio2.yaml",
        "test_after_train": False,
    },
    "ratio2_p3_mul": {
        "tag": "ratio2_p3_mul",
        "local_data": "configs/rgbt3m_ratio2_grouped_micro.yaml",
        "smoke_data": "configs/rgbt3m_ratio2_grouped_smoke.yaml",
        "full_data": "configs/rgbt3m_ratio2_protocol_a.yaml",
        "model": "configs/yolov8n_dual_p3_mul_ratio2.yaml",
        "test_after_train": False,
    },
    "ratio2_p3_centered_mul": {
        "tag": "ratio2_p3_centered_mul",
        "local_data": "configs/rgbt3m_ratio2_grouped_micro.yaml",
        "smoke_data": "configs/rgbt3m_ratio2_grouped_smoke.yaml",
        "full_data": "configs/rgbt3m_ratio2_protocol_a.yaml",
        "model": "configs/yolov8n_dual_p3_centered_mul_ratio2.yaml",
        "test_after_train": False,
    },
    # G/H/I are opt-in via train.py --experiment. Leave the existing batch matrix intact.
    "ratio2_p3_half_centered_mul": {
        "tag": "ratio2_p3_half_centered_mul",
        "local_data": "configs/rgbt3m_ratio2_grouped_micro.yaml",
        "smoke_data": "configs/rgbt3m_ratio2_grouped_smoke.yaml",
        "full_data": "configs/rgbt3m_ratio2_protocol_a.yaml",
        "model": "configs/yolov8n_dual_p3_half_centered_mul_ratio2.yaml",
        "test_after_train": False,
    },
    "ratio2_cross_layer_ir_align": {
        "tag": "ratio2_cross_layer_ir_align",
        "local_data": "configs/rgbt3m_ratio2_grouped_micro.yaml",
        "smoke_data": "configs/rgbt3m_ratio2_grouped_smoke.yaml",
        "full_data": "configs/rgbt3m_ratio2_protocol_a.yaml",
        "model": "configs/yolov8n_dual_cross_layer_ir_align_ratio2.yaml",
        "test_after_train": False,
    },
    "ratio2_cross_layer_ir_spatial_gate": {
        "tag": "ratio2_cross_layer_ir_spatial_gate",
        "local_data": "configs/rgbt3m_ratio2_grouped_micro.yaml",
        "smoke_data": "configs/rgbt3m_ratio2_grouped_smoke.yaml",
        "full_data": "configs/rgbt3m_ratio2_protocol_a.yaml",
        "model": "configs/yolov8n_dual_cross_layer_ir_spatial_gate_ratio2.yaml",
        "test_after_train": False,
    },
    "ratio2_cross_layer_p345": {
        "tag": "ratio2_cross_layer_p345",
        "local_data": "configs/rgbt3m_ratio2_grouped_micro.yaml",
        "smoke_data": "configs/rgbt3m_ratio2_grouped_smoke.yaml",
        "full_data": "configs/rgbt3m_ratio2_protocol_a.yaml",
        "model": "configs/yolov8n_dual_cross_layer_p345_ratio2.yaml",
        "test_after_train": False,
    },
    "ratio2_cross_layer_p34": {
        "tag": "ratio2_cross_layer_p34",
        "local_data": "configs/rgbt3m_ratio2_grouped_micro.yaml",
        "smoke_data": "configs/rgbt3m_ratio2_grouped_smoke.yaml",
        "full_data": "configs/rgbt3m_ratio2_protocol_a.yaml",
        "model": "configs/yolov8n_dual_cross_layer_p34_ratio2.yaml",
        "test_after_train": False,
    },
    "ratio2_cross_layer_p35": {
        "tag": "ratio2_cross_layer_p35",
        "local_data": "configs/rgbt3m_ratio2_grouped_micro.yaml",
        "smoke_data": "configs/rgbt3m_ratio2_grouped_smoke.yaml",
        "full_data": "configs/rgbt3m_ratio2_protocol_a.yaml",
        "model": "configs/yolov8n_dual_cross_layer_p35_ratio2.yaml",
        "test_after_train": False,
    },
    # These extensions only run when explicitly selected.
    "ratio2_cross_layer_p35_peak": {
        "tag": "L_peak",
        "local_data": "configs/rgbt3m_ratio2_grouped_micro.yaml",
        "smoke_data": "configs/rgbt3m_ratio2_grouped_smoke.yaml",
        "full_data": "configs/rgbt3m_ratio2_protocol_a.yaml",
        "model": "configs/yolov8n_dual_cross_layer_p35_peak_ratio2.yaml",
        "test_after_train": False,
    },
    "ratio2_cross_layer_p35_igate": {
        "tag": "L_Igate",
        "local_data": "configs/rgbt3m_ratio2_grouped_micro.yaml",
        "smoke_data": "configs/rgbt3m_ratio2_grouped_smoke.yaml",
        "full_data": "configs/rgbt3m_ratio2_protocol_a.yaml",
        "model": "configs/yolov8n_dual_cross_layer_p35_igate_ratio2.yaml",
        "test_after_train": False,
    },
    "ratio2_cross_layer_p3_half_centered_mul": {
        "tag": "B_G",
        "local_data": "configs/rgbt3m_ratio2_grouped_micro.yaml",
        "smoke_data": "configs/rgbt3m_ratio2_grouped_smoke.yaml",
        "full_data": "configs/rgbt3m_ratio2_protocol_a.yaml",
        "model": "configs/yolov8n_dual_cross_layer_p3_half_centered_mul_ratio2.yaml",
        "test_after_train": False,
    },
    "ratio2_cross_layer_p3_pointwise_mul": {
        "tag": "B_mul",
        "local_data": "configs/rgbt3m_ratio2_grouped_micro.yaml",
        "smoke_data": "configs/rgbt3m_ratio2_grouped_smoke.yaml",
        "full_data": "configs/rgbt3m_ratio2_protocol_a.yaml",
        "model": "configs/yolov8n_dual_cross_layer_p3_pointwise_mul_ratio2.yaml",
        "test_after_train": False,
    },
    "ratio2_cross_layer_ir_p2_peak_preserve": {
        "tag": "B_peak",
        "local_data": "configs/rgbt3m_ratio2_grouped_micro.yaml",
        "smoke_data": "configs/rgbt3m_ratio2_grouped_smoke.yaml",
        "full_data": "configs/rgbt3m_ratio2_protocol_a.yaml",
        "model": "configs/yolov8n_dual_cross_layer_ir_p2_peak_preserve_ratio2.yaml",
        "test_after_train": False,
    },
    "ratio2_cross_layer_ir_p2_avg_residual": {
        "tag": "B_avg",
        "local_data": "configs/rgbt3m_ratio2_grouped_micro.yaml",
        "smoke_data": "configs/rgbt3m_ratio2_grouped_smoke.yaml",
        "full_data": "configs/rgbt3m_ratio2_protocol_a.yaml",
        "model": "configs/yolov8n_dual_cross_layer_ir_p2_avg_residual_ratio2.yaml",
        "test_after_train": False,
    },
    "ratio2_cross_layer_p3_ir_peak_residual": {
        "tag": "B_peak_P3",
        "local_data": "configs/rgbt3m_ratio2_grouped_micro.yaml",
        "smoke_data": "configs/rgbt3m_ratio2_grouped_smoke.yaml",
        "full_data": "configs/rgbt3m_ratio2_protocol_a.yaml",
        "model": "configs/yolov8n_dual_cross_layer_p3_ir_peak_residual_ratio2.yaml",
        "test_after_train": False,
    },
    "ratio2_cross_layer_ir_gated_alignment": {
        "tag": "H_gate",
        "local_data": "configs/rgbt3m_ratio2_grouped_micro.yaml",
        "smoke_data": "configs/rgbt3m_ratio2_grouped_smoke.yaml",
        "full_data": "configs/rgbt3m_ratio2_protocol_a.yaml",
        "model": "configs/yolov8n_dual_cross_layer_ir_gated_alignment_ratio2.yaml",
        "test_after_train": False,
    },
    "ratio2_cross_layer_p23_concat": {
        "tag": "B_P2cross",
        "local_data": "configs/rgbt3m_ratio2_grouped_micro.yaml",
        "smoke_data": "configs/rgbt3m_ratio2_grouped_smoke.yaml",
        "full_data": "configs/rgbt3m_ratio2_protocol_a.yaml",
        "model": "configs/yolov8n_dual_cross_layer_p23_concat_ratio2.yaml",
        "test_after_train": False,
    },
    "ratio2_simple": {
        "tag": "ratio2_simple",
        "local_data": "configs/rgbt3m_ratio2_grouped_micro.yaml",
        "smoke_data": "configs/rgbt3m_ratio2_grouped_smoke.yaml",
        "full_data": "configs/rgbt3m_ratio2_grouped.yaml",
        "model": "configs/yolov8n_dual_simple_ratio2.yaml",
    },
    "ratio2_adapter": {
        "tag": "ratio2_adapter",
        "local_data": "configs/rgbt3m_ratio2_grouped_micro.yaml",
        "smoke_data": "configs/rgbt3m_ratio2_grouped_smoke.yaml",
        "full_data": "configs/rgbt3m_ratio2_grouped.yaml",
        "model": "configs/yolov8n_dual_adapter_ratio2.yaml",
    },
    "ratio2_gated": {
        "tag": "ratio2_gated",
        "local_data": "configs/rgbt3m_ratio2_grouped_micro.yaml",
        "smoke_data": "configs/rgbt3m_ratio2_grouped_smoke.yaml",
        "full_data": "configs/rgbt3m_ratio2_grouped.yaml",
        "model": "configs/yolov8n_dual_gated_ratio2.yaml",
    },
    "hierafire": {
        "tag": "hierafire",
        "local_data": "configs/rgbt3m_grouped_ratio1_micro.yaml",
        "smoke_data": "configs/rgbt3m_grouped_ratio1_smoke.yaml",
        "full_data": "configs/rgbt3m_grouped_ratio1.yaml",
        "model": "configs/hierafire.yaml",
    },
}


# Opt-in matrix, separate from the historical core/all runs. Both profiles use the same 19 holdouts.
_TEMPORAL_CONFIGS = {
    "temporal_ir": ("ir", "yolov8n_single_p2"),
    "temporal_rgb": ("rgb", "yolov8n_single_p2"),
    "temporal_feature_up": ("2cls", "yolov8n_dual_concat_ratio2"),
    "temporal_cross_all": ("2cls", "yolov8n_dual_cross_all_ratio2"),
    "temporal_input_up": ("2cls", "yolov8n_dual_input_up_ratio2"),
}
TEMPORAL_EXPERIMENTS = tuple(_TEMPORAL_CONFIGS)
for tag, (modality, model) in _TEMPORAL_CONFIGS.items():
    data = f"configs/rgbt3m_ratio2_temporal_{modality}.yaml"
    EXPERIMENT_REGISTRY[tag] = dict(
        tag=tag, model=f"configs/{model}.yaml", full_data=data, local_data=data, test_after_train=False
    )

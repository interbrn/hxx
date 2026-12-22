# 模型归档清单

新增 111 份 best.pt，通过 Git LFS 保存，合计 1.025 GiB；另列出此前已经由普通 Git 跟踪的 11 份历史权重。

权重保持原始运行路径，完整 SHA-256、种子、训练记录轮数与统一指标见 [CSV](model_manifest.csv) / [JSON](model_manifest.json)。该清单只描述归档状态，权重之间的正式比较须采用相同协议和评价器。

## 使用说明

- `formal_100_epoch` 表示 results.csv 记录至少 100 轮，正式指标以对应复评记录为准。
- `historical_short_or_interrupted` 为保留的历史短跑或中断检查点，不纳入 100 轮主表。
- `frozen_detector_source_adaptation` 为冻结 C 检测器后联合训练来源适配器的路由模型，包含四种来源组合，不等同于四个独立完整检测器。
- `legacy_tracked_checkpoint` 为原有普通 Git 权重，本次未改写其历史。
- `recorded_epochs` 按 results.csv 实际行数记录；历史续训任务应结合原批次报告核对训练总量。

下载前安装 Git LFS，使用 `git lfs pull --include="<权重相对路径>"` 获取指定新增权重。数据和逐轮完整检查点保留在实验存储。

## Temporal19 及来源适配

| 组别 | 记录轮数 | 种子 | 归档类型 | 权重 |
| --- | ---: | ---: | --- | --- |
| temporal_cross_all | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/temporal19_20261215_223002_WyTgo4x7/temporal_cross_all/weights/best.pt) |
| temporal_feature_up | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/temporal19_20261215_223002_WyTgo4x7/temporal_feature_up/weights/best.pt) |
| temporal_input_up | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/temporal19_20261215_223002_WyTgo4x7/temporal_input_up/weights/best.pt) |
| temporal_ir | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/temporal19_20261215_223002_WyTgo4x7/temporal_ir/weights/best.pt) |
| temporal_rgb | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/temporal19_20261215_223002_WyTgo4x7/temporal_rgb/weights/best.pt) |
| two_five_fixed | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/temporal19_cross3_fixed_20261219/two_five_fixed/weights/best.pt) |
| two_fixed | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/temporal19_cross3_fixed_20261219/two_fixed/weights/best.pt) |
| two_four_fixed | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/temporal19_cross3_fixed_20261219/two_four_fixed/weights/best.pt) |
| three | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/temporal19_cross6_20261218/three/weights/best.pt) |
| two_three | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/temporal19_cross6_20261218/two_three/weights/best.pt) |
| two_three_five | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/temporal19_cross6_20261218/two_three_five/weights/best.pt) |
| two_three_four | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/temporal19_cross6_20261218/two_three_four/weights/best.pt) |
| two_three_four_repeat | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/temporal19_cross6_20261218/two_three_four_repeat/weights/best.pt) |
| two_three_repeat | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/temporal19_cross6_20261218/two_three_repeat/weights/best.pt) |
| three_four | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/temporal19_cross_p34_20261220/three_four/weights/best.pt) |
| four | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/temporal19_cross_p4_20261220/four/weights/best.pt) |
| C_s1 | 100 | 1 | formal_100_epoch | [best.pt](../runs/detect/temporal19_multiseed_20261221/C_s1/weights/best.pt) |
| C_s2 | 100 | 2 | formal_100_epoch | [best.pt](../runs/detect/temporal19_multiseed_20261221/C_s2/weights/best.pt) |
| E_s1 | 100 | 1 | formal_100_epoch | [best.pt](../runs/detect/temporal19_multiseed_20261221/E_s1/weights/best.pt) |
| E_s2 | 100 | 2 | formal_100_epoch | [best.pt](../runs/detect/temporal19_multiseed_20261221/E_s2/weights/best.pt) |
| four_s1 | 100 | 1 | formal_100_epoch | [best.pt](../runs/detect/temporal19_multiseed_20261221/four_s1/weights/best.pt) |
| four_s2 | 100 | 2 | formal_100_epoch | [best.pt](../runs/detect/temporal19_multiseed_20261221/four_s2/weights/best.pt) |
| two_three_five_s1 | 100 | 1 | formal_100_epoch | [best.pt](../runs/detect/temporal19_multiseed_20261221/two_three_five_s1/weights/best.pt) |
| two_three_five_s2 | 100 | 2 | formal_100_epoch | [best.pt](../runs/detect/temporal19_multiseed_20261221/two_three_five_s2/weights/best.pt) |
| C_oldgeom | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/temporal19_oldgeom_20261222/C_oldgeom/weights/best.pt) |
| P2_oldgeom | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/temporal19_oldgeom_20261222/P2_oldgeom/weights/best.pt) |
| calibration | 100 | 0 | frozen_detector_source_adaptation | [best.pt](../runs/detect/temporal19_source_predictor_20261221/calibration/weights/best.pt) |

## 历史协议及早期对照

| 组别 | 记录轮数 | 种子 | 归档类型 | 权重 |
| --- | ---: | ---: | --- | --- |
| ratio2_adapter | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/protocol_a_parallel_20261201_1829_95truyjo/ratio2_adapter/weights/best.pt) |
| ratio2_concat | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/protocol_a_parallel_20261201_1829_95truyjo/ratio2_concat/weights/best.pt) |
| ratio2_simple | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/protocol_a_parallel_20261201_1829_95truyjo/ratio2_simple/weights/best.pt) |
| A_P2cross | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_A_P2cross_vwq_u7_6/A_P2cross/weights/best.pt) |
| A_P4cross | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_A_P4cross_c6xjx3qh/A_P4cross/weights/best.pt) |
| A_P5cross | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_A_P5cross_gomp2gt_/A_P5cross/weights/best.pt) |
| B_G | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_B_G_4zy78lu9/B_G/weights/best.pt) |
| B_P2cross | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_B_P2cross_p79yos60/B_P2cross/weights/best.pt) |
| B_avg | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_B_avg_itwgwujl/B_avg/weights/best.pt) |
| B_mul | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_B_mul_855eaper/B_mul/weights/best.pt) |
| B_peak_P3 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_B_peak_P3_s97reo5m/B_peak_P3/weights/best.pt) |
| B_peak | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_B_peak_o78uegp2/B_peak/weights/best.pt) |
| H_gate | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_H_gate_77r8z9wh/H_gate/weights/best.pt) |
| J_P2cross | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_J_P2cross_bdzhoaaj/J_P2cross/weights/best.pt) |
| J_P3same | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_J_P3same__kxc9jbm/J_P3same/weights/best.pt) |
| K_P2cross | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_K_P2cross_iu29wwj2/K_P2cross/weights/best.pt) |
| L_Igate | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_L_Igate_fecje6y3/L_Igate/weights/best.pt) |
| L_P2cross | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_L_P2cross_o8m8qard/L_P2cross/weights/best.pt) |
| L_peak | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_L_peak_42pjhtod/L_peak/weights/best.pt) |
| P2P4P5_cross | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_P2P4P5_cross_tz21pirm/P2P4P5_cross/weights/best.pt) |
| P2P4_E | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_P2P4_E_75y28l58/P2P4_E/weights/best.pt) |
| P2P4_cross | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_P2P4_cross_xtqc279k/P2P4_cross/weights/best.pt) |
| P2P5_cross | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_P2P5_cross_h203_mew/P2P5_cross/weights/best.pt) |
| A | 3 | 0 | historical_short_or_interrupted | [best.pt](../runs/detect/ratio2_ab_20261203_101729_g904izko/A/weights/best.pt) |
| B | 3 | 0 | historical_short_or_interrupted | [best.pt](../runs/detect/ratio2_ab_20261203_101729_g904izko/B/weights/best.pt) |
| A | 40 | 0 | historical_short_or_interrupted | [best.pt](../runs/detect/ratio2_ab_20261203_104816_de6fpu25/A/weights/best.pt) |
| B | 40 | 0 | historical_short_or_interrupted | [best.pt](../runs/detect/ratio2_ab_20261203_104816_de6fpu25/B/weights/best.pt) |
| A | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_ab_20261203_170823_4ydl4l5b/A/weights/best.pt) |
| B | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_ab_20261203_170823_4ydl4l5b/B/weights/best.pt) |
| C | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_ab_20261204_083702_14njs4a3/C/weights/best.pt) |
| B_box9 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_box9_20261204_185326/B_box9/weights/best.pt) |
| G | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_gh_setup_ru68lzef/G/weights/best.pt) |
| H | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_gh_setup_ru68lzef/H/weights/best.pt) |
| I | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_i_v47auqj7/I/weights/best.pt) |
| J | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_j_mp97fct0/J/weights/best.pt) |
| K | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_k_ncdwr1mx/K/weights/best.pt) |
| L | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_l_03ixjetz/L/weights/best.pt) |
| P2P4_avg | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_night7_20261212_2300/group_32/results/P2P4_avg/train_xrdu8vyv/P2P4_avg/weights/best.pt) |
| B_mulBlock0 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_night7_20261212_2300/group_34/results/B_mulBlock0/train_ogl1ibof/B_mulBlock0/weights/best.pt) |
| B_mulBlock100 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_night7_20261212_2300/group_35/results/B_mulBlock100/train_zuwdwmbr/B_mulBlock100/weights/best.pt) |
| P2P4_mulBlock50 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_night7_20261212_2300/group_36/results/P2P4_mulBlock50/train_66yal_b4/P2P4_mulBlock50/weights/best.pt) |
| P2P4_mulBlock100 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_night7_20261212_2300/group_37/results/P2P4_mulBlock100/train_6_a06u0h/P2P4_mulBlock100/weights/best.pt) |
| L_mulBlock50 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_night7_20261212_2300/group_38/results/L_mulBlock50/train_0k_t467_/L_mulBlock50/weights/best.pt) |
| P2P4_peak_Igate4 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_night7_20261212_2300/group_45/results/P2P4_peak_Igate4/train_g0vx_aor/P2P4_peak_Igate4/weights/best.pt) |
| P2P4_mul_box9 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_night8_QsxIaZ9i/group_46/results/P2P4_mul_box9/train__dnan6tm/P2P4_mul_box9/weights/best.pt) |
| P2P4_peak_box9 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_night8_QsxIaZ9i/group_47/results/P2P4_peak_box9/train_sy2ui7p4/P2P4_peak_box9/weights/best.pt) |
| P2P4_Igate4_box9 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_night8_QsxIaZ9i/group_48/results/P2P4_Igate4_box9/train_u8nmtzj_/P2P4_Igate4_box9/weights/best.pt) |
| P2P4_mul_peak_Igate4 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_night8_QsxIaZ9i/group_49/results/P2P4_mul_peak_Igate4/train_faxo9ftz/P2P4_mul_peak_Igate4/weights/best.pt) |
| P2P4_mul_Igate4_box9 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_night8_QsxIaZ9i/group_50/results/P2P4_mul_Igate4_box9/train_wtbuea6e/P2P4_mul_Igate4_box9/weights/best.pt) |
| P2P4_mul_peak_box9 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_night8_QsxIaZ9i/group_51/results/P2P4_mul_peak_box9/train_62lyn3pc/P2P4_mul_peak_box9/weights/best.pt) |
| P2P4_peak_Igate4_box9 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_night8_QsxIaZ9i/group_52/results/P2P4_peak_Igate4_box9/train_hqsyas9s/P2P4_peak_Igate4_box9/weights/best.pt) |
| P2P4_mul_peak_Igate4_box9 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_night8_QsxIaZ9i/group_53/results/P2P4_mul_peak_Igate4_box9/train_4o5_t853/P2P4_mul_peak_Igate4_box9/weights/best.pt) |
| D | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_p3_def100_si5dlg0_/D/weights/best.pt) |
| E | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_p3_def100_si5dlg0_/E/weights/best.pt) |
| F | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_p3_def100_si5dlg0_/F/weights/best.pt) |
| A_P2_Igate | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/A_P2_Igate/train_lfhogr2n/A_P2_Igate/weights/best.pt) |
| A_ratio1 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/A_ratio1/train_tqpn9oge/A_ratio1/weights/best.pt) |
| B_mulBlock0 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/B_mulBlock0/train_38q82sev/B_mulBlock0/weights/best.pt) |
| B_mul_C | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/B_mul_C/train_9krrh_qr/B_mul_C/weights/best.pt) |
| B_mul_box9 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/B_mul_box9/train_cp905hao/B_mul_box9/weights/best.pt) |
| B_mul_peak | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/B_mul_peak/train_vhzqco2b/B_mul_peak/weights/best.pt) |
| K_P2cross_mul | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/K_P2cross_mul/train_vlx30x9x/K_P2cross_mul/weights/best.pt) |
| L_mulBlock50 | 63 | 0 | historical_short_or_interrupted | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/L_mulBlock50/train_v6va5eqr/L_mulBlock50/weights/best.pt) |
| P2P4_Igate4 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/P2P4_Igate4/train_ip53us9w/P2P4_Igate4/weights/best.pt) |
| P2P4_add | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/P2P4_add/train_iz3jn47p/P2P4_add/weights/best.pt) |
| P2P4_align4 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/P2P4_align4/train_7oh8hz60/P2P4_align4/weights/best.pt) |
| P2P4_align4_gate | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/P2P4_align4_gate/train_v1hru4em/P2P4_align4_gate/weights/best.pt) |
| P2P4_avg | 12 | 0 | historical_short_or_interrupted | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/P2P4_avg/train_3ziqgn1i/P2P4_avg/weights/best.pt) |
| P2P4_box9 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/P2P4_box9/train_x_yws32y/P2P4_box9/weights/best.pt) |
| P2P4_mix4 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/P2P4_mix4/train_wetwsxzz/P2P4_mix4/weights/best.pt) |
| P2P4_mul | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/P2P4_mul/train_t_wumckg/P2P4_mul/weights/best.pt) |
| P2P4_mul2 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/P2P4_mul2/train_kdko9e54/P2P4_mul2/weights/best.pt) |
| P2P4_mul24 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/P2P4_mul24/train_6elus7gm/P2P4_mul24/weights/best.pt) |
| P2P4_mul4 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/P2P4_mul4/train_gzt4uwb0/P2P4_mul4/weights/best.pt) |
| P2P4_mulBlock100 | 64 | 0 | historical_short_or_interrupted | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/P2P4_mulBlock100/train_5a0hd51_/P2P4_mulBlock100/weights/best.pt) |
| P2P4_mul_Igate4 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/P2P4_mul_Igate4/train_1r29zf5x/P2P4_mul_Igate4/weights/best.pt) |
| P2P4_mul_peak | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/P2P4_mul_peak/train_5t6n1ucm/P2P4_mul_peak/weights/best.pt) |
| P2P4_peak | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/P2P4_peak/train_ibo7x0sb/P2P4_peak/weights/best.pt) |
| P2P4_peak_IRP1 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/P2P4_peak_IRP1/train_mhpgw7wm/P2P4_peak_IRP1/weights/best.pt) |
| P2P4_peak_IRP3 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/P2P4_peak_IRP3/train_l9nl1a2u/P2P4_peak_IRP3/weights/best.pt) |
| P2P4_peak_P4only | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/P2P4_peak_P4only/train_1ydacszh/P2P4_peak_P4only/weights/best.pt) |
| P2P4_select4 | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/P2P4_select4/train_vfwb34nx/P2P4_select4/weights/best.pt) |
| P2P5_mul | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/P2P5_mul/train_h9g__9n1/P2P5_mul/weights/best.pt) |
| Small_fire_box | 100 | 0 | formal_100_epoch | [best.pt](../runs/detect/ratio2_queue_o6cqKDDf/results/Small_fire_box/train_fekjsit0/Small_fire_box/weights/best.pt) |
| ir | 100 |  | legacy_tracked_checkpoint | [best.pt](../artifacts/rgbt3m_20261122_e100/ir/weights/best.pt) |
| ratio1_concat | 100 |  | legacy_tracked_checkpoint | [best.pt](../artifacts/rgbt3m_20261122_e100/ratio1_concat/weights/best.pt) |
| ratio2_adapter | 100 |  | legacy_tracked_checkpoint | [best.pt](../artifacts/rgbt3m_20261122_e100/ratio2_adapter/weights/best.pt) |
| ratio2_concat | 100 |  | legacy_tracked_checkpoint | [best.pt](../artifacts/rgbt3m_20261122_e100/ratio2_concat/weights/best.pt) |
| ratio2_gated | 100 |  | legacy_tracked_checkpoint | [best.pt](../artifacts/rgbt3m_20261122_e100/ratio2_gated/weights/best.pt) |
| ratio2_simple | 100 |  | legacy_tracked_checkpoint | [best.pt](../artifacts/rgbt3m_20261122_e100/ratio2_simple/weights/best.pt) |
| rgb | 100 |  | legacy_tracked_checkpoint | [best.pt](../artifacts/rgbt3m_20261122_e100/rgb/weights/best.pt) |
| concat_1to1 | 100 |  | legacy_tracked_checkpoint | [best.pt](../artifacts/rgbt3m_protocol_a_20261125_e100_raw_ir/concat_1to1/weights/best.pt) |
| concat_2to1 | 100 |  | legacy_tracked_checkpoint | [best.pt](../artifacts/rgbt3m_protocol_a_20261125_e100_raw_ir/concat_2to1/weights/best.pt) |
| ir | 100 |  | legacy_tracked_checkpoint | [best.pt](../artifacts/rgbt3m_protocol_a_20261125_e100_raw_ir/ir/weights/best.pt) |
| rgb | 100 |  | legacy_tracked_checkpoint | [best.pt](../artifacts/rgbt3m_protocol_a_20261125_e100_raw_ir/rgb/weights/best.pt) |

# 数据与模型配置

数据 YAML 定义样本划分和输入尺寸，模型 YAML 定义双流结构和融合方式。[实验注册表](../tools/experiment_registry.py) 将 `train.py --experiment` 的模式名映射到两类配置。`--data`、`--model` 可以显式覆盖相应文件。

## 数据配置

| 文件 | 用途 |
| --- | --- |
| [rgbt3m_ratio2_protocol_a.yaml](rgbt3m_ratio2_protocol_a.yaml) | 2∶1 协议 A。内部 `val` 选权重，`test` 用于方案定稿后的官方测试。 |
| [rgbt3m_ratio2_grouped.yaml](rgbt3m_ratio2_grouped.yaml) | 2∶1 整视频分组，使用仓库内的 `splits/*_grouped.txt`。 |
| [rgbt3m_grouped_ratio1.yaml](rgbt3m_grouped_ratio1.yaml) | 1∶1 整视频分组。核心矩阵还有相应的 RGB-only 和 IR-only 配置。 |
| [rgbt3m_ratio2_grouped_micro.yaml](rgbt3m_ratio2_grouped_micro.yaml) · [rgbt3m_ratio2_grouped_smoke.yaml](rgbt3m_ratio2_grouped_smoke.yaml) | 小样本流程验证。 |

`--data-root` 覆盖 YAML 的 `path`。RGB、IR 和 YOLO 标签须逐对对应，类别为 `fire=0` 和 `person=1`。数据 YAML 按**高、宽**填写尺寸，RGB 为 `[480, 640]`，2∶1 IR 为 `[240, 320]`。双流前向接收 6 通道张量，内部通道顺序为 IR 后接 RGB，框以 RGB 为参考。划分细节见[样本清单说明](../splits/README.md)。

## 模型配置

| 模式 | 模型 YAML | 用途 |
| --- | --- | --- |
| `ratio1_concat` | [yolov8n_dual_concat.yaml](yolov8n_dual_concat.yaml) | 1∶1 直接拼接 |
| `ratio2_concat` | [yolov8n_dual_concat_ratio2.yaml](yolov8n_dual_concat_ratio2.yaml) | A/D，2∶1 同层直接拼接 |
| `ratio2_cross_layer_concat` | [yolov8n_dual_cross_layer_concat_ratio2.yaml](yolov8n_dual_cross_layer_concat_ratio2.yaml) | B，IR P2 投影后与 RGB P3 拼接 |
| `ratio2_cross_layer_concat_blur` | [yolov8n_dual_cross_layer_concat_blur_ratio2.yaml](yolov8n_dual_cross_layer_concat_blur_ratio2.yaml) | C，在 B 的 IR P2 投影前做 3×3 平均模糊 |
| `ratio2_p3_mul` | [yolov8n_dual_p3_mul_ratio2.yaml](yolov8n_dual_p3_mul_ratio2.yaml) | E，原生 IR P3 与对应的 2×2 RGB 特征相乘 |
| `ratio2_p3_centered_mul` | [yolov8n_dual_p3_centered_mul_ratio2.yaml](yolov8n_dual_p3_centered_mul_ratio2.yaml) | F，在 E 的交互支路启用 `mean_center_p3` |
| `ratio2_simple` | [yolov8n_dual_simple_ratio2.yaml](yolov8n_dual_simple_ratio2.yaml) | 固定等权融合 |
| `ratio2_adapter` | [yolov8n_dual_adapter_ratio2.yaml](yolov8n_dual_adapter_ratio2.yaml) | 特征适配后等权融合 |
| `ratio2_gated` | [yolov8n_dual_gated_ratio2.yaml](yolov8n_dual_gated_ratio2.yaml) | 门控融合 |

扩展模式 `ratio1_gated` 和 `hierafire` 也在注册表维护。`server_full` 本身是训练配置档，实际数据划分由模式或 `--data` 决定。E/F 的 `server_full` 默认选协议 A 且关闭训后独立测试。直接通过 `train.py` 做 A/B/C 或 D 的内部对照时，建议显式传入协议 A YAML 及 `--no-test-after-train`。命令见[根 README](../README.md)。

# RGBT-3M 可见光与热红外跨分辨率目标检测

本毕业设计基于 YOLOv8n 构建可见光（RGB）与热红外（IR）双流检测器，在 RGBT-3M 上检测火焰（`fire=0`）和人员（`person=1`）。研究面对分辨率不一致的两路输入，应从红外哪一层取特征、送到 RGB 哪一层，以及这种取法在什么条件下有效。

标准 RGB 输入为 **640×480（宽×高）**。1∶1 实验使用同尺寸 IR，2∶1 实验使用 **320×240** IR。命令行 `--imgsz` 和数据 YAML 的尺寸字段按**高、宽**填写。标签和预测框均以 RGB 为坐标参考。

## 研究主线与当前结论

**红外分辨率降低丢了什么 → 跨层补回了什么 → 为什么只对部分目标和场景有效。**

以下为截至 **2026-12-15** 的阶段结论。跨层按 RGB 融合位置命名：在 2∶1 下，跨 P2／P3／P4／P5 分别将原生 IR P1／P2／P3／P4 送入对应的 RGB 层。

**当前验证缺口：严格按视频隔离的正式重训与评价尚未补齐。** 以下机制观察与布局结果主要来自协议 A，只支持该协议及已查样本范围；跨视频泛化仍待验证。

- **一、分辨率降低后，丢了什么？**
  - **1∶1 同层 → 2∶1 同层后，分数不足是漏检主因。**
    - 同阈值仍多漏，阈值升高进一步加重。
    - 部分人员响应变弱、变散，分类加权响应下降。
    - P2、P3 红外特征也可能抬高非人员分数。
  - **定位和后处理也有损失。**
  - **损失集中在小目标，人员主要来自 video2。**
  - **输入细节减少只能解释部分损失。**
    - 网格与训练后参数存在交互，尚不能独立分摊贡献。

- **二、跨层拼接补回了什么？**
  - **找回部分降分辨率损失目标。**
    - 跨 P2 保留的红外细节，帮助部分小人员恢复分数、改善定位。
    - P3 的空间成分支撑部分火焰检出；P4、P5 的两路空间信息影响部分火焰打分。
  - **部分组合的类别区分增强，尚未解释新增找回。**
    - 探针改善未必传到检测，两路互补净增益未稳定扩大。
  - **跨层并非越多越好，收益取决于搭配。**
    - 单层：仅 P2、P5 的总体 AP 提升，仅 P3、P4 回退。
    - 双层：相比仅 P2，P2＋P4 增火焰、减人员；相比全同层，P2＋P5 两类检出均增加。
    - 三层：本批 P2＋P3＋P4 的总体 AP 最高；四层全跨低于全同层。

- **三、为什么只对部分目标和场景有效？**
  - **空间成分会改变候选评分和定位。**
    - 原候选掉分后，其他候选可能接替；单个位置掉分不等于最终漏检。
  - **同一信息对不同目标的作用不同。**
    - 代表样本中既有破坏空间成分后重漏，也有删去部分成分后找回。
    - 仍需把这些局部作用与各布局的新增找回、新丢失及视频差异对应，形成取层条件。

**证据范围：** 布局 AP 方向来自本批统一 COCOeval；固定工作点检出、类别探针和冻结干预分别解释。小波已覆盖 P2—P5 的七个代表布局、40 帧，不能推广为全部 TEST 或所有布局的统一机制。网格路径还包含有效感受野、插值和对齐变化；高低频不直接等同于细节和语义。

## 实验和数据划分

| 划分 | 用途 | 配置 |
| --- | --- | --- |
| 协议 A | 6,574 对训练、1,200 对内部验证、80 对隔离。用内部验证选权重，在 3,366 对官方测试样本上复评。 | [协议 A 数据配置](configs/rgbt3m_ratio2_protocol_a.yaml) · [划分明细](splits/rgbt3m_protocol_a/README.md) |
| 整视频分组 | 以整视频留出评估跨视频表现。具体实验以当次 YAML 和清单为准。 | [2∶1 整视频分组配置](configs/rgbt3m_ratio2_grouped.yaml) |
| CPU micro | 使用小样本检查读取、训练和输出。结果用于流程验证。 | [配置说明](configs/README.md) |

协议 A 的训练集和内部验证集包含同源视频，验证按连续时段划出。**官方 TEST 已用于当前布局比较和机制分析，相关结果属于研究性对照，不再视为未参与分析的独立盲测。** 报告结果时注明划分、轮数、权重和评价器。两条实验线共用直接拼接基线，但回答不同的问题。

**分组复核计划：** 已有 `train_grouped.txt`／`val_grouped.txt`／`test_grouped.txt`（6,937／3,094／1,189 对）在视频 ID 上互斥。代表模型需按该划分从共同预训练初始化重新训练，仅用 VAL 选模和确定设置，再评价冻结后的模型；旧协议 A 权重见过其中部分测试帧，不能靠换清单复评补齐。论文分别报告“协议 A 对照”和“按视频分组复核”。视频互斥不自动保证事件、地点或跨视频近重复也已隔离；该划分涉及的视频亦曾参与历史分析，不能追认为全程未见的盲测。

| 实验线 | 组别 | `--experiment` | P3 融合 |
| --- | --- | --- | --- |
| 跨层拼接 | A | `ratio2_concat` | 同层 IR P3 双线性上采样后与 RGB P3 拼接 |
| 跨层拼接 | B | `ratio2_cross_layer_concat` | 原生 IR P2 经 1×1 卷积后与 RGB P3 拼接 |
| 跨层拼接 | C | `ratio2_cross_layer_concat_blur` | 在 B 的 IR P2 投影前加 3×3 平均模糊 |
| 同层 2×2 融合 | D - Baseline Concat | `ratio2_concat` | 与 A 使用相同模型配置 |
| 同层 2×2 融合 | E - P3 2x2 Multiply | `ratio2_p3_mul` | 一个原生 IR P3 格子分别与对应的四个 RGB P3 位置相乘 |
| 同层 2×2 融合 | F - P3 2x2 Mean-Centered Multiply | `ratio2_p3_centered_mul` | 在 E 的交互支路中，RGB 四个位置先逐通道减去组内均值 |

输入为标准 2∶1 尺寸时，RGB P3 为 80×60、IR P3 为 40×30。E/F 把两路 P3 各投影到 8 个通道，交互结果与原 RGB、上采样后的原 IR 拼接，再投影回原输出通道数。**F 对 E**检验去均值的作用，两组应使用相同初始化和训练配方。A 的结果可在数据、权重和训练配方一致时作为 D。

## 安装与准备

在仓库根目录运行命令。在虚拟环境中先安装与设备匹配的 PyTorch 和 torchvision，再安装项目依赖。代码使用仓库自带的 `ultralytics/`。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# 小火焰诊断及跨层对照额外依赖 COCOeval
python -m pip install pycocotools
```

Windows PowerShell 可用 `.\.venv\Scripts\Activate.ps1` 激活环境，并用 `python -m pip install -r requirements-cpu.txt` 安装 CPU 依赖。

数据集单独准备。`--data-root` 指向包含以下目录的数据根。成对的 RGB、IR 图像和 YOLO 标签使用相同相对路径及文件名主干。

```text
RGBT-3M/
├── RGB/
├── IR/
└── labels_fire_person/
```

以下 Bash 示例的 `DATA_ROOT` 和 `COCO_WEIGHTS` 需要替换为实际路径。COCO 权重使用训练前的 YOLOv8n COCO 权重。

## 运行示例

### 本地 CPU 检查

```bash
DATA_ROOT=/path/to/RGBT-3M
python tools/validate_project.py --profile local_cpu --experiments core --data-root "$DATA_ROOT"
python train.py --profile local_cpu --experiment ratio2_concat \
  --data-root "$DATA_ROOT" --dry-run
```

`--dry-run` 打印配置。核对后去掉该参数可运行 CPU micro 训练。完整核心矩阵通过 `python tools/run_experiments.py --profile local_cpu --experiments core --data-root "$DATA_ROOT"` 启动。

### 协议 A 跨层拼接

```bash
DATA_ROOT=/path/to/RGBT-3M
COCO_WEIGHTS=/path/to/yolov8n.pt

python -m tools.run_ratio2_ab --mode both \
  --data-root "$DATA_ROOT" --coco-weights "$COCO_WEIGHTS" \
  --epochs 100 --batch 16 --seed 0
```

`both` 需要两张空闲 GPU，启动器按物理 GPU 的 UUID 分配。只有一张空卡时可分别使用 `--mode A` 或 `--mode B`。运行 C 时用 `--mode C --reference-run "$B_RUN"`，并将 `B_RUN` 设为已完成且含 B 的运行目录。这样可复用 B 的初始化、数据和训练预算。可用 `--dry-run` 检查启动配置。

### 协议 A 同层 2×2 融合

```bash
DATA_ROOT=/path/to/RGBT-3M
COCO_WEIGHTS=/path/to/yolov8n.pt

python train.py --profile server_full --experiment ratio2_p3_mul \
  --data configs/rgbt3m_ratio2_protocol_a.yaml --data-root "$DATA_ROOT" \
  --coco-weights "$COCO_WEIGHTS" --epochs 100 --batch 16 --seed 0 \
  --name E_p3_multiply_100 --no-test-after-train
```

F 使用 `--experiment ratio2_p3_centered_mul --name F_p3_centered_multiply_100`，其他训练条件保持一致。用 `--dry-run` 检查解析，或用 `--epochs 1` 和独立运行名做训练链路试跑。正式比较使用同一份 COCO 权重和种子从头训练，使用完整的 100 轮调度。

协议 A 的服务器配方默认使用 AdamW、`batch=16`、`nbs=64`、余弦学习率和成对 Mosaic，最后 10 轮关闭 Mosaic。初始化将 COCO 权重迁移到 RGB、IR 骨干和共享的 SPPF（快速空间金字塔池化层），每 10 轮保存定期检查点。

### 验证和测试复评

- 用 [val.py](val.py) 和本轮的数据配置复评 `val`。小火焰诊断用 [tools/ratio2_ab_diagnostics.py](tools/ratio2_ab_diagnostics.py)，其 CLI 接收 `--weights`、`--data`、`--data-root` 和 `--project`。小火焰以 RGB 标注框面积小于 `32²` 像素² 定义，AP75 和 AP50–95 用 COCOeval。漏检与火焰误报候选按置信度 ≥0.25、匹配 IoU ≥0.50 统计。
- 用 [tools/test_checkpoint.py](tools/test_checkpoint.py) 复评 YAML 的 `test`。当前官方 TEST 已参与研究分析；后续若需独立泛化检验，应使用未参与方案分析的划分。

```bash
python tools/test_checkpoint.py \
  --weights /path/to/best.pt --data configs/rgbt3m_ratio2_protocol_a.yaml \
  --data-root "$DATA_ROOT" --device 0 --name protocol_a_final_test
```

单对图像可用 [predict.py](predict.py) 输入 `--weights`、`--rgb`、`--ir` 和 `--ratio 2`，结果默认写入 `runs/predict/`。1∶1 权重使用 `--ratio 1`。

共享服务器上先确认物理 GPU 可用。用 GPU UUID 设置 `CUDA_VISIBLE_DEVICES` 后，给 `train.py` 传 `--device ""`，以沿用当前进程的设备可见范围。

## 仓库导览

| 文件或目录 | 职责 |
| --- | --- |
| [train.py](train.py) · [val.py](val.py) · [predict.py](predict.py) | 训练、内部验证、单对图像推理的入口 |
| [configs/](configs/README.md) · [实验注册表](tools/experiment_registry.py) | 模型与数据 YAML，以及运行模式到配置的映射 |
| [splits/](splits/README.md) | 官方清单、协议 A、整视频分组和流程检查小样本 |
| [双流模型](ultralytics/nn/tasks.py) · [融合模块](ultralytics/nn/modules/) | 模型前向、红外特征选择和融合实现 |
| [配对数据加载](ultralytics/data/dataset.py) · [检测训练器](ultralytics/models/yolo/detect/train.py) | 样本读取、增强与协议 A 初始化和选模 |
| [demo/](demo/README.md) · [tests/](tests/) | 单对图像示例、张量及模型检查 |
| [docs/](docs/README.md) | 实验记录、诊断和复现指南 |

训练输出默认在 `runs/detect/`。单组先看 `args.yaml`、`results.csv`、`weights/best.pt`，协议 A 另看 `coco_initialization.json`。跨层入口还生成 `comparison_manifest.json`、`comparison_results.json` 和逐组内部验证目录。最终测试结果见测试运行目录的 `test_metrics.json`。批量入口会保护已有结果，有有效测试指标时跳过，有 `last.pt` 时续训，只有 `best.pt` 时保留运行目录。使用独立的 `--run-tag` 区分实验批次。数据、训练输出、权重和凭据留在本地或服务器。

```bash
python -m pytest -q
git diff --check
```

发布和再分发请遵守 Ultralytics 与数据集提供方的许可及引用要求。

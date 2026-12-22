# RGBT-3M 跨分辨率可见光与热红外目标检测

基于 YOLOv8n 与定制 Ultralytics 框架的 RGB/IR 双流检测研究，面向 RGBT-3M 数据集中的火焰（`fire=0`）和人员（`person=1`）。项目比较单模态、同层融合、输入端上采样和跨层融合，分析红外分辨率降低后的信息损失，以及不同融合位置对类别、目标尺寸和检测稳定性的影响。

## 功能与研究范围

- 成对 RGB/IR 数据加载、同步增强、双流训练及图像对推理。
- RGB 640×480、IR 320×240 的跨分辨率检测，以及同分辨率对照。
- P2–P5 融合位置与红外来源的配置和实际前向校验。
- 总体、分类别、分尺寸评价，三种子重复训练和固定权重干预。
- 训练权重、实验配置、结果表和机制分析报告归档。

尺寸以**宽×高**表示，命令行 `--imgsz` 使用**高、宽**。标签和检测框以原始 RGB 图像坐标为准。代码包含对 Ultralytics 的修改，运行时应使用本仓库的 `ultralytics/`。

## 安装

已验证环境为 Linux、Python 3.12.3、PyTorch 2.6.0+cu124、torchvision 0.21.0+cu124、CUDA 12.4，仓库框架版本为 Ultralytics 8.3.63。完整训练使用 CUDA，CPU 可用于读取和前向检查。

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/interbrn/hxx.git
cd hxx
python -m venv .venv
source .venv/bin/activate
# 先根据设备安装匹配的 PyTorch / torchvision，再安装项目依赖。
python -m pip install -r requirements.txt
python -m pip install pycocotools
```

PyTorch 安装方式见[官方安装页](https://pytorch.org/get-started/locally/)。`pycocotools` 用于复现历史 COCOeval 报告。

## 数据准备

数据集须从 [RGBT-3M 数据集发布方](https://complex.ustc.edu.cn/sjwwataset/list.htm)另行获取。RGB、IR 与 YOLO 标签应保持相同的相对路径及文件名主干。

```text
RGBT-3M/
├── RGB/
├── IR/
└── labels_fire_person/
```

项目使用两个检测类别，不包括烟雾类别。原始 IR 文件可能与 RGB 具有相同画布尺寸，2∶1 设置在模型路径中通过区域平均降采样形成实际低分辨率输入。

| 协议 | TRAIN / VAL / TEST（图像对） | 评价用途 |
| --- | --- | --- |
| [Temporal19](configs/rgbt3m_ratio2_temporal_2cls.yaml) | 6,518 / 2,799 / 1,713 | 当前协议，8 个视频的 19 个连续时段留出，TEST 边界设置 5 对隔离帧 |
| [协议 A](configs/rgbt3m_ratio2_protocol_a.yaml) | 6,574 / 1,200 / 3,366 | 历史对照，使用官方 TEST 复评，另有 80 对隔离帧 |
| [整视频分组](configs/rgbt3m_ratio2_grouped.yaml) | 6,937 / 3,094 / 1,189 | 视频 ID 互斥的复核清单，尚未完成代表模型的正式重训 |

Temporal19 提供时段隔离，同一视频仍可出现在不同集合。当前 Temporal19 TEST 和历史官方 TEST 均已用于方案比较与机制分析。它们的结果支持相应协议下的研究性比较，独立跨视频或外部数据泛化仍需验证。不同划分和增强设置的分数应分别报告。

## 模型定义

| 名称 | 实现 |
| --- | --- |
| C，同层特征上采样 | 低分辨率 IR 提取特征后，各层上采样至对应 RGB 网格并融合 |
| E，输入端上采样 | 低分辨率 IR 在进入 Backbone 前放大，再进行同层融合 |
| P235 | RGB P2、P3、P5 分别接收 IR P1、P2、P4，RGB P4 保持同层来源 |
| P4 | 仅 RGB P4 接收 IR P3，其余位置保持同层来源 |

跨层按 **RGB 目的层**命名，2∶1 下 RGB P(n) 的跨层来源为原生 IR P(n−1)。实际布局以归档的 `layout_training.json`、`layout_best.json` 和前向校验为准。历史批次曾存在 P3 默认回退导致的命名偏差，保留了原记录及真实布局映射，见[新划分实验记录](docs/2026-12-19_新划分跨层融合实验进展.md)。

## 训练与推理

以下命令在仓库根目录运行。设置实际数据目录和相同的 YOLOv8n COCO 预训练权重路径。每次训练使用独立名称和输出目录。

### Temporal19 训练

以下以 C 为例。E 使用 `--experiment temporal_input_up`；P235 使用 `--experiment temporal_cross_all` 并显式指定 `configs/yolov8n_dual_cross_layer_p235_ratio2.yaml`。

```bash
DATA_ROOT=/path/to/RGBT-3M
COCO_WEIGHTS=/path/to/yolov8n.pt

python train.py --profile server_full --experiment temporal_feature_up \
  --data configs/rgbt3m_ratio2_temporal_2cls.yaml --data-root "$DATA_ROOT" \
  --coco-weights "$COCO_WEIGHTS" --imgsz 480 640 \
  --epochs 100 --batch 16 --nbs 64 --workers 4 --seed 0 \
  --optimizer AdamW --lr0 0.001 --lrf 0.01 --weight-decay 0.0005 \
  --warmup-epochs 3 --warmup-momentum 0.8 --warmup-bias-lr 0 \
  --cos-lr --cls 0.5 --no-aux --save-period 1 --test-after-train \
  --device 0 --project runs/detect/reproduction --name C_seed0
```

首次运行可添加 `--dry-run` 检查解析结果。正式配方使用成对 Mosaic，最后 10 轮关闭；`degrees=0`、`shear=0`、`perspective=0`，其余参数以对应模型的 `args.yaml` 为准。三种子实验使用 seed 0、1、2，每组训练 100 轮，通过 VAL 选择 `best.pt`。归档批次的配置和实际布局校验见[模型清单](docs/model_catalog.md)。

### TEST 评价

```bash
python tools/test_checkpoint.py \
  --weights /path/to/best.pt \
  --data configs/rgbt3m_ratio2_temporal_2cls.yaml --data-root "$DATA_ROOT" \
  --imgsz 480 640 --batch 1 --device 0 \
  --project runs/detect/reproduction --name test_C_seed0
```

该入口输出总体及分类别 Ultralytics 指标。分尺寸结果使用项目扩展评价器，定义见下节；历史 COCOeval 结果保留评价器标签。

### 单对图像推理

```bash
python predict.py --weights /path/to/best.pt \
  --rgb /path/to/rgb.jpg --ir /path/to/ir.jpg \
  --ratio 2 --imgsz 480 640 --device cuda:0 --output runs/predict/example
```

输入须为配准图像对。1∶1 权重使用 `--ratio 1`，输出包含两种模态的检测可视化。

## 结果与评价口径

以下结果来自 Temporal19 TEST。总体、分类别与分尺寸 AP 均采用本仓库 **Ultralytics 8.3.63** 的匹配及 `compute_ap` 积分，IoU 从 0.50 到 0.95。面积分档是项目扩展，极小目标为原始 RGB 框面积小于 16² 像素²。推理使用 `conf=0.001`、NMS IoU 0.7、`max_det=300`。

数值单位为 %，`±` 表示 seed 0、1、2 的样本标准差。结果从已归档预测统一重算，相对原始 Ultralytics 指标的最大绝对差约为 0.011 个百分点，来自预测导出时的舍入。

| 方案 | 总体 AP50–95 | 火焰 AP50–95 | 人员 AP50–95 | 极小人员 AP50–95 |
| --- | ---: | ---: | ---: | ---: |
| C，同层特征上采样 | 44.12 ± 0.90 | 38.32 ± 0.90 | 49.93 ± 0.98 | 30.59 ± 1.51 |
| E，输入端上采样 | **45.68 ± 0.41** | **40.60 ± 0.50** | **50.75 ± 0.62** | 30.66 ± 2.34 |
| P235 | 45.09 ± 0.81 | 39.78 ± 0.67 | 50.40 ± 1.28 | **32.30 ± 1.61** |
| 仅 P4 跨层 | 44.26 ± 0.64 | 37.99 ± 0.62 | 50.53 ± 1.12 | 31.50 ± 2.56 |

E 在这四种方案中具有最高总体均值和最小总体标准差。P235 的极小人员 AP 在三个种子中均高于 C 和 E，框与分类分数交换分析显示定位输出的收益方向更一致。固定权重空间干预表明，已训练 P235 模型依赖 IR P2→RGB P3 路径的信息，该信息可经 Neck 影响 P2 检测头。干预证据描述已有模型的依赖关系，尚不能直接预测改变布局后重新训练的效果。

完整的 26 个正式模型、160 个预测条件、类别与尺寸结果，以及两组几何增强对照见[统一评价报告](runs/detect/temporal19_ultralytics_unified_20261222/结果汇总.md)。历史协议 A 及 COCOeval 报告见[文档索引](docs/README.md)。

## 预训练结果与实验归档

本仓库归档各实验的 `best.pt`、配置、训练曲线与结果表。[模型清单](docs/model_catalog.md)提供权重路径、训练记录轮数、种子、协议及 SHA-256。历史短跑和中断任务单独标识，主结果表只收录对应正式实验。

新增权重使用 [Git LFS](https://git-lfs.com/) 保存。仅获取代码和报告时可跳过权重下载，再按需拉取某一模型。

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/interbrn/hxx.git
cd hxx
git lfs install
# 将 include 路径替换为模型清单中的权重路径。
git lfs pull --include="runs/detect/temporal19_multiseed_20261221/E_s1/weights/best.pt"
```

数据集图像、逐轮完整检查点、原始激活缓存和大批量预测文件由实验存储保留。归档脚本中的服务器绝对路径记录了原执行环境，迁移复现时须替换为当前路径。

## 目录与文档

| 入口 | 内容 |
| --- | --- |
| [train.py](train.py) / [val.py](val.py) / [predict.py](predict.py) | 训练、验证与图像对推理 |
| [configs/](configs/README.md) / [splits/](splits/README.md) | 模型、数据配置与划分清单 |
| [ultralytics/nn/](ultralytics/nn/) | 双流网络、融合模块与真实来源路由 |
| [tools/](tools/) / [tests/](tests/) | 批量实验、评价与功能检查 |
| [docs/](docs/README.md) | 实验协议、结果与复现文档 |
| [模型清单](docs/model_catalog.md) / [报告清单](docs/experiment_reports.md) | 归档权重与实验报告索引 |

功能检查可运行 `python -m pytest -q`。问题反馈请通过 [GitHub Issues](https://github.com/interbrn/hxx/issues)，并附提交号、配置、环境及最小复现步骤。

## 许可与引用

本项目基于 Ultralytics，仓库保留上游 AGPL-3.0 声明及作者信息，相关要求见 [Ultralytics 许可说明](https://www.ultralytics.com/license)和 [pyproject.toml](pyproject.toml)。数据使用与再分发遵循数据集发布方的条款。研究中使用 RGBT-3M 时，请引用[数据集论文](https://www.mdpi.com/2072-4292/17/15/2593)；使用检测框架时请遵循 [Ultralytics 的引用说明](https://github.com/ultralytics/ultralytics#citation)。

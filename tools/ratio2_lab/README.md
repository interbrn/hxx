# 跨分辨率融合独立实验入口

**结果状态（2026-12-14）：编号1–53已全部完成。** 完整方案、训练/best/VAL/TEST证据及最新排名见[实验主记录第18节](../../docs/2026-12-02_协议A_2比1融合100轮基线与诊断.md#latest-20261214)。额外两个0号命名对照不计入53项统计。

服务器工作目录为 `/home/huangxinxin/undergraduate-github`。使用项目现有解释器。

```bash
cd /home/huangxinxin/undergraduate-github
R2PY=/home/huangxinxin/undergraduate/.venv/bin/python
"$R2PY" -m tools.ratio2_lab --list
"$R2PY" -m tools.ratio2_lab --group P2P4_mul --dry-run
```

编号 1–53 对应实验方案表。额外列出 B 的 50% 与 P2P4 的 0% 两个分块交互对照，让 0%／50%／100% 可以在同一实现和初始化下比较。每次执行只选一组。结果在 `runs/detect/ratio2_lab/<实验名>/<阶段_随机后缀>/`。训练时另存实际模型 YAML、数据 YAML、名单副本、训练配置和权重来源。

## 使用已有权重

```bash
# 组 5，只粗化 B_mul 的主拼接路。组 5–11 可单独做。
"$R2PY" -m tools.ratio2_lab --group 5 --run --gpu 0 --allow-shared-gpu

# 组 39，用 L_peak 检人，B_mul 检火。默认内部验证。
"$R2PY" -m tools.ratio2_lab --group 39 --run --gpu 0 --allow-shared-gpu

# 组 42，P2P4_cross 与 B_mul 双向换框，再用 A_P2cross、B_peak 各做一组。
"$R2PY" -m tools.ratio2_lab --group 42 --run --gpu 0 --allow-shared-gpu

# 组 44，复用全图检测器做热峰 ROI，默认每图最多 1 个。
"$R2PY" -m tools.ratio2_lab --group 44 --run --gpu 0 --allow-shared-gpu
```

第 42 组使用既有换框规则，面积区间是 `[256, 1024)` 原始 RGB 像素²，最小配对 IoU 为 0.50。只改配对后的框坐标。用 `--donor A_P2cross` 等可限定单个来源。第 44 组可用 `--donor B_peak` 换裁剪检测器。

第 43 组可单独拟合小评分侧头。主模型保持冻结，侧头只读取协议 A 训练清单。评估时核验侧头绑定的主权重和 train／val 清单哈希。

```bash
"$R2PY" -m tools.ratio2_lab --group 43 --fit-score --gpu 0 --allow-shared-gpu
"$R2PY" -m tools.ratio2_lab --group 43 --run --score-weights "/上一步输出目录/score.pt" --gpu 0 --allow-shared-gpu
```

输出分数中 `inference_scope=whole_predictor` 表示计时涵盖组合预测器和内部 NMS／ROI，单模型 `single_model_forward` 单列前向。比较耗时优先统一设备与负载，并用 `pipeline_ms_per_image`。

## 独立训练与复评

```bash
# 从母组归档的共同起点训练一组，结束后内部复评。
"$R2PY" -m tools.ratio2_lab --group P2P4_mul --train --gpu 0 --allow-shared-gpu --eval-after

# 从母组 best.pt 做 20 轮微调。可用 --weights 指定已有兼容权重。
"$R2PY" -m tools.ratio2_lab --group P2P4_mul --train --init-from-best --epochs 20 --gpu 0 --allow-shared-gpu --eval-after

# 使用该组实际 best.pt 单独进行官方 test。
"$R2PY" -m tools.ratio2_lab --group P2P4_mul --eval --weights "/该组实际路径/weights/best.pt" --split test --gpu 0 --allow-shared-gpu
```

`--train` 默认沿用母组归档的 100 轮配方与共同起点。`--init-from-best` 是使用已有权重的微调，初始化方式会写入清单。`A_ratio1` 使用 A 的起点、相同 RGB 尺寸与协议清单，将 IR 输入改为 640×480，适合作为同协议 1∶1 缺项对照。第 29 组按增强和缩放后的 RGB 输入坐标判断小火焰，阈值为 1024 像素²，对应框的 CIoU 权重增加 50%。分类和 DFL 保持原配方。正式指标仍按原始 RGB 坐标计算。

`--gpu 0` 在导入 PyTorch 前解析物理卡的 UUID。`--allow-shared-gpu` 允许共享。`--smoke-images 4` 仅用于有界诊断或评价，优先抽取带小火焰标注的不同视频。正式 test 使用归档官方的 3,366 对清单并核对哈希。

## 分路诊断产物

第 5–11 组输出 `summary.json`、`per_target.csv`、有代表性错例时的 `examples.png`。统计包含同一格点的分数和 IoU、全格点最大 IoU、定位达标后的最高分，以及最终命中。分目标尺寸、视频汇总。目标／背景掩码只使用在冻结诊断中。位移以原生 IR 像素计，正值表示将图像内容朝右或朝下移动。

固定／动态 P4 混合从相同的 50/50 比例起步。P4 对齐每方向的初始位移为零、上限为 8 个 RGB 像素。局部 IR P3 热峰副本与原始路共享卷积参数并分开统计 BN。该对照保留两份 BN，推理时跳过全模型 Conv-BN 合并，比较延迟时需计入这一差别。

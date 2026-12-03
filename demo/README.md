# 单对 RGB/IR 图像示例

示例从已配对的数据中读取一对图像，用于检查输入、标签或模型前向。请从仓库根目录执行。`--split` 是原数据集中的目录名，`--file-name` 带扩展名。选择两路都存在的文件。

| 脚本 | 检查内容 |
| --- | --- |
| [read.py](read.py) | 读取一对 RGB/IR 图像，打印尺寸和标签路径 |
| [draw_label.py](draw_label.py) | 在配对图上绘制 YOLO 标签 |
| [tensor.py](tensor.py) | 构造并检查 6 通道输入张量 |
| [show.py](show.py) | 保存配对图预览到 `runs/demo/` |
| [forward.py](forward.py) · [forword.py](forword.py) | 运行 1∶1 模型前向，后者保留旧入口 |
| [fusion.py](fusion.py) | 检查 1∶1 各阶段的特征尺寸和直接融合 |
| [ratio2.py](ratio2.py) | 逐层打印直接拼接基线的 RGB、原生 IR、插值 IR 和融合特征形状 |
| [full_ratio2.py](full_ratio2.py) | 按模型真实入口跑一次完整的 2∶1 前向 |
| [pair_io.py](pair_io.py) | 共用的配对读取和张量转换 |

```bash
DATA_ROOT=/path/to/RGBT-3M
IMAGE=video1_frame_00432.jpg
python demo/read.py --data-root "$DATA_ROOT" --split train --file-name "$IMAGE"
python demo/ratio2.py --data-root "$DATA_ROOT" --split train --file-name "$IMAGE"
python demo/full_ratio2.py --data-root "$DATA_ROOT" --split train --file-name "$IMAGE" \
  --model configs/yolov8n_dual_p3_centered_mul_ratio2.yaml
```

`ratio2.py` 手动走同层插值，用它检查 A/D 的基本尺寸关系。检查 B/C/E/F 结构时使用 `full_ratio2.py --model` 和对应的 [模型 YAML](../configs/README.md)，让模型自行选择 IR 特征。要用训练权重画检测框，请用根目录 [predict.py](../predict.py)。

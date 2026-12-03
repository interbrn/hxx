# 数据划分清单

清单按图像对记录相对路径或文件名主干。RGB、IR 和标签使用相同的相对路径及主干。清单的用途由数据 YAML 的 `train`、`val` 和 `test` 字段指定，行首 `train/` 或 `val/` 表示样本在原数据集中的目录。

| 清单 | 用途 |
| --- | --- |
| [rgbt3m_protocol_a/](rgbt3m_protocol_a/README.md) | 6,574 对训练、1,200 对内部验证、80 对隔离。官方 3,366 对另存为 `test.txt`，用于最终评分。 |
| [train_grouped.txt](train_grouped.txt) · [val_grouped.txt](val_grouped.txt) · [test_grouped.txt](test_grouped.txt) | RGBT-3M 整视频分组，用于评估跨视频表现。 |
| `*_grouped_micro.txt` · `*_grouped_smoke.txt` | 小样本流程检查，使用对应的 [数据 YAML](../configs/README.md)。 |
| [rgbt3m/](rgbt3m/) · [rgbt_wildfire/](rgbt_wildfire/) | HieraFire 使用的原始清单。目录内沿用 `train.txt` 与 `val.txt` 的命名。 |

## HieraFire 原始清单

| 数据 | 训练 | 原始验证 | 合计 |
| --- | ---: | ---: | ---: |
| RGBT-3M | 7,854 | 3,366 | 11,220 |
| RGB-Wildfire | 1,162 | 205 | 1,367 |

可从[中国科学技术大学数据集页面](https://complex.ustc.edu.cn/sjwwataset/list.htm)获取原始数据。运行本项目的协议 A 时，在 [协议 A 数据 YAML](../configs/rgbt3m_ratio2_protocol_a.yaml) 中使用仓库内的清单，通过 `--data-root` 指定实际数据目录。

协议 A 在同源视频内按时间段留出验证。需要跨视频证据时，使用整视频分组配置，并在报告中注明实际使用的清单版本。

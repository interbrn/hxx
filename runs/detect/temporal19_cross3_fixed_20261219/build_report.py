"""Create a timestamped-status Markdown report from the actual server archives."""
import csv
import json
import statistics
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT=Path('/home/huangxinxin/undergraduate-github').resolve()
RUNS=ROOT/'runs/detect'
OLD=RUNS/'temporal19_20261215_223002_WyTgo4x7'
CROSS=RUNS/'temporal19_cross6_20261218'
FIXED=RUNS/'temporal19_cross3_fixed_20261219'
DIAG=RUNS/'temporal_cross6_diagnostics_20261219/summary'
P5=RUNS/'p5_neck_intervention_20261219/full/summary'
ASSOC=RUNS/'spatial_effect_association_20261219/summary'
DEST=ROOT/'docs/2026-12-19_新划分跨层融合实验进展.md'
now=datetime.now(ZoneInfo('Asia/Shanghai'))


def table(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return [{k.strip():v.strip() for k,v in row.items()} for row in csv.DictReader(f)]


def link(path,name):
    return f'[{name}](../{path.relative_to(ROOT).as_posix()})'


def color(value,kind):
    colors={'best':'#16803c','base':'#1765a5','risk':'#c62828','pending':'#b26b00'}
    return f'<span style="color:{colors[kind]}"><b>{value}</b></span>'


def best_val(path):
    if not path.is_file():return None,None,[]
    rows=table(path);rows=[r for r in rows if r.get('epoch') and r.get('metrics/mAP50-95(B)')]
    if not rows:return None,None,[]
    best=max(rows,key=lambda r:float(r['metrics/mAP50-95(B)']))
    return int(float(best['epoch'])),100*float(best['metrics/mAP50-95(B)']),rows


names=['temporal_ir','temporal_rgb','temporal_feature_up','temporal_cross_all','temporal_input_up','two_three_repeat','three','two_three','two_three_four','two_three_five','two_three_four_repeat']
labels=dict(zip(names,['A 仅 IR','B 仅 RGB','C 特征上采样','D 全跨层','E 输入上采样','two_three_repeat','three','two_three','two_three_four','two_three_five','two_three_four_repeat']))
layout=dict(zip(names,['单模态 IR','单模态 RGB','同层','P2＋P3＋P4＋P5','输入上采样后同层','P2＋P3','P3','P2＋P3','P2＋P3＋P4','P2＋P3＋P5','P2＋P3＋P4']))
fixed={'two_fixed':('P2',0),'two_five_fixed':('P2＋P5',1),'two_four_fixed':('P2＋P4',2)}
results={row['group']:row for row in table(CROSS/'comparison_11.csv')}
for name,(stages,_) in fixed.items():
    path=FIXED/'coco_reval'/name/'comparison.json'
    if path.is_file():
        d=json.loads(path.read_text());c=d['cocoeval'];results[name]={'group':name,'coco_AP50_95':100*c['AP50-95'],'fire_AP':100*c['per_class']['fire']['AP50-95'],'person_AP':100*c['per_class']['person']['AP50-95'],'fire_small_AP':100*c['per_class']['fire']['AP_small'],'person_small_AP':100*c['per_class']['person']['AP_small'],'ultralytics_AP50_95':100*d['ultralytics_same_pass']['metrics/mAP50-95(B)']}
        names.append(name);labels[name]=name;layout[name]=stages

lines=[]
def add(*items):lines.extend(items)
add('# RGBT-3M 新划分与跨分辨率融合实验进展','',f'> 更新于北京时间 **{now:%Y-%m-%d %H:%M:%S}**。本页仅记录当前新划分与新增强协议下的实验。','',
    '🟩 **绿色**：当前最优、已验证收益；🟦 **蓝色**：基线；🟨 **橙色**：进行中或待验证；🟥 **红色**：回退、结构错误或稳定性问题。','',
    '## 1. 研究问题和实验主线','',
    '**红外下采样改变了什么 → RGB/IR 各层保留什么 → 跨层如何补偿 → 怎样选取来源层与融合位置 → 在什么条件下有效。**','',
    '## 2. 新划分与新数据增强','',
    '| 配置项 | 本批实验实际设置 |','|---|---|',
    '| 数据集 | RGBT-3M，火焰与人员两类 |',
    '| 新划分 | **TRAIN 6,518 对 / VAL 2,799 对 / TEST 1,713 对** |',
    '| 测试留出 | 同一批 8 个视频，19 个连续时段，测试段两侧各 5 对隔离帧 |',
    '| 原始输入 | RGB 640×480，IR 320×240（2∶1） |',
    '| 检测尺度 | P2–P5 |','| 预训练 | 同一 YOLOv8n COCO 权重 |','| 训练 | 100 epoch，batch 16，nbs 64，workers 4，seed 0，AMP，AdamW |',
    '| 学习率 | lr0 0.001，余弦衰减，lrf 0.01，warmup 3 epoch |','| 辅助 Head | 关闭 |',
    '| 权重 | 每轮保存，VAL mAP50–95 选 best.pt |','| TEST | 先 Ultralytics，再 COCOeval 统一复评 |','',
    '| 增强项 | 旧协议 | 新协议 |','|---|---:|---:|','| Mosaic | 1.0 | 1.0（最后10轮关闭） |','| 旋转（degrees） | 8 | **0** |','| 剪切（shear） | 2 | **0** |','| 透视（perspective） | 0.0003 | **0** |',
    '| 平移 / 缩放 | 0.05 / 0.15 | 0.05 / 0.15 |','| 水平 / 垂直翻转 | 0.5 / 0.1 | 0.5 / 0.1 |','| HSV H/S/V | 0.005 / 0.2 / 0.2 | 0.005 / 0.2 / 0.2 |','| Mixup / Copy-paste | 0 / 0 | 0 / 0 |','',
    '六组及补跑实验的实际输入清单已核对 SHA256，与 A–E 一致。新 TEST 包含 1,805 个火焰、944 个人员目标。划分仍来自相同视频，后续独立视频泛化需要单独验证。','',
    '## 3. 已完成实验结果','',
    '下表以正式 COCOeval 复评的 AP50–95 为主要比较口径，Ultralytics 结果另列，单位均为 %。','',
    '| 实验 | 实际跨层位置/方式 | 最佳 VAL（轮次） | COCO 总体 AP | 火焰 AP | 人员 AP | Ultralytics 总体 AP | 状态 |','|---|---|---:|---:|---:|---:|---:|---|')
best={col:max(float(r[col]) for r in results.values()) for col in ('coco_AP50_95','fire_AP','person_AP','ultralytics_AP50_95')}
c=float(results['temporal_feature_up']['coco_AP50_95'])
for name in names:
    r=results[name];run=(OLD if name.startswith('temporal_') else FIXED if name in fixed else CROSS)/name
    ep,val,_=best_val(run/'results.csv');v=f'{val:.2f} ({ep})' if val is not None else '—'
    formatted=[]
    for col in ('coco_AP50_95','fire_AP','person_AP','ultralytics_AP50_95'):
        x=float(r[col]);s=f'{x:.2f}'
        if x==best[col]:s=color(s,'best')
        elif name=='temporal_feature_up':s=color(s,'base')
        elif col=='coco_AP50_95' and not name.startswith('temporal_') and x<c-.1:s=color(s,'risk')
        formatted.append(s)
    add(f'| {labels[name]} | {layout[name]} | {v} | '+' | '.join(formatted)+' | 🟩 已复评 |')

add('', '### 当前直接结论','',
    '- **双流融合有效**：C/D/E 的总体 Ultralytics AP 为 44.60% / 45.19% / 45.22%，比最好的单模态 B 高约 9–10 个百分点。',
    '- **跨层并非越多越好**：当前已完成的真实 P2＋P3＋P5（`two_three_five`）COCO 总体 AP **44.15%**，高于 C 42.86%、D 43.05%、E 43.15%；人员 AP **50.28%**。E 火焰 AP **38.36%**，仍为已完成原 11 组中的最高值。',
    '- **稳定性需要注意**：相同实际布局 P2＋P3 的两次 COCO AP 42.87/42.41，差 0.46 个百分点；P2＋P3＋P4 为 43.26/41.58，差 **1.68 个百分点**，已超过最优组合相对 E 的约 0.99 个百分点优势。单次结果仅能说明候选方案具有潜力。','',
    '- **三组补跑全部完成**：真正 P2、P2＋P5、P2＋P4 的 COCO AP 分别为 42.25、42.57、42.40%，总体均低于 C 42.86%。P2＋P4 的人员 AP 49.03%，火焰 AP 35.76%，呈现类别取舍。P2＋P3＋P5 仍是当前最优候选。','',
    f'数据来源：{link(FIXED/"comparison_14.csv","14组统一复评汇总")}；{link(CROSS/"comparison_11.csv","之前11组复评汇总")}；{link(CROSS/"layout_names.json","实际结构与名称映射")}。','',
    '## 4. 实际结构校验与补跑安排','',
    '🟥 最初三组 YAML 虽然设置了指定层级，但旧 P3 回退分支使未选择 P3 的配置仍执行跨层。已核对真实模型连线，将结果重命名，并修复该分支。','',
    '| 原实验名称 | 当前服务器名称 | 实际位置 |','|---|---|---|','| two | two_three_repeat | P2＋P3 |','| two_five | two_three_five | P2＋P3＋P5 |','| two_four | two_three_four_repeat | P2＋P3＋P4 |','',
    '补跑模型在训练前、实际 Trainer 建立后均校验四个融合位置；训练完成后会再次校验 best.pt 的真实连线，然后自动进行 COCOeval。','',
    '| 实验 | 实际跨层 | 物理 GPU | 已完成轮次 | 当前 VAL AP | 当前最佳 VAL AP（轮次） | 状态 | 预计训练剩余 |','|---|---|---:|---:|---:|---:|---|---|')
etas=[]
for name,(stages,gpu) in fixed.items():
    run=FIXED/name;file=run/'results.csv';ep,val,rows=best_val(file)
    if rows:
        n=int(float(rows[-1]['epoch']));current=f'{100*float(rows[-1]["metrics/mAP50-95(B)"]):.2f}%';best_v=f'{val:.2f}% ({ep})'
    else:n=0;current=best_v='—'
    if (FIXED/'coco_reval'/name/'comparison.json').is_file():status='🟩 已复评';eta='已完成'
    elif (run/'test_metrics.json').is_file():status='🟨 等待/正在复评';eta='训练完成'
    elif n>=100:status='🟨 TEST';eta='训练完成'
    elif rows:
        status='🟨 '+('训练中' if (run/'layout_training.json').exists() else '初始化')
        times=[float(r['time']) for r in rows[-6:]];intervals=[b-a for a,b in zip(times,times[1:]) if b>a]
        sec=statistics.median(intervals) if intervals else float(rows[-1]['time'])/max(1,n)
        elapsed=max(0,now.timestamp()-file.stat().st_mtime);remaining=max(0,sec*(100-n)-elapsed);end=now+timedelta(seconds=remaining);etas.append(end)
        eta=f'约 {remaining/3600:.1f} 小时（{end:%m-%d %H:%M}）'
    else:status='🟨 初始化';eta='—'
    add(f'| {name} | {stages} | {gpu} | {color(str(n)+"/100","pending") if n<100 else "100/100"} | {current} | {best_v} | {status} | {eta} |')

add('')
if etas:add(f'按最近若干轮速度估计，最后一组训练约在 **{max(etas):%m-%d %H:%M}** 完成，之后还有三组 COCO 复评。共享卡负载改变会影响该时间。','')
add(f'补跑目录：{link(FIXED,"temporal19_cross3_fixed_20261219")}；合并结果生成于 `comparison_14.csv`。','',
    '## 5. 特征与检测机制已经得到的证据','',
    '### 5.1 分层特征与目标需求','',
    '- 单模态：IR 浅层对火焰/背景的类别可分性较好；RGB 对人员/背景的可分性贯穿 Backbone、Neck 和 Head。',
    '- C 同层上采样：浅层火焰类别可读性保留，但目标区域归一化空间响应波动减小。',
    '- `two_three_five` 相比 C：极小人员 AP 28.53%→**33.06%**（+4.53 个百分点），全部人员净增 42 个检出，其中极小人员净增 40 个。62 个新增人员在两组均有 IoU≥0.5 的候选，最高合格分类分数中位数 0.097→**0.533**，这些最高分均来自 P2。火焰净增 29 个，同时固定阈值误报候选由 332 增至 378。',
    '- 不同实际跨层位置与 C 相比，融合后的空间响应波动普遍增加。以下为实际跨层模型之间的范围，统计的是空间响应波动增大的 ROI 比例。','',
    '| 实际跨层位置 | 火焰区域 | 人员区域 | 未标注背景区域 | 直接判断 |','|---|---:|---:|---:|---|',
    '| P2 | 97.7%–100% | 88.3%–97.0% | 42.5%–54.4% | 🟩 目标选择性较明显 |',
    '| P3 | 76.9%–92.6% | 84.4%–95.7% | 55.9%–63.5% | 🟨 目标与背景均改变 |',
    '| P4 | 87.8%–90.3% | 91.0%–95.2% | 82.6%–84.0% | 🟨 背景变化明显 |',
    '| P5 | 74.3%–84.4% | 74.4%–76.4% | 79.2%–80.1% | 🟨 波动本身不能区分有效信息 |','',
    'P2 的人员空间波动变化与分类分数变化在六个实际跨 P2 模型中均呈弱至中等正相关（Spearman 0.196–0.354），在 `two_three_five` 的极小人员中为 **0.493**。P3 火焰的相关性普遍较弱且为负；P4 没有观察到稳定方向。','',
    '分层热图：'+ ' · '.join(link(DIAG/'renamed_heatmaps'/f'readability_P{p}.png',f'P{p}') for p in range(2,6)) + ' · '+link(DIAG/'renamed_heatmaps/spatial_variation.png','空间响应热图')+'。',
    f'逐目标关联统计：{link(ASSOC/"target_outcome_association.csv","特征变化与检出关联")}。','',
    '### 5.2 P5 是否通过 Neck 补充其他尺度？','',
    '冻结真实 P2＋P3＋P5（`two_three_five`）权重，保持 P2–P4 的直接融合输出完全一致，仅干预 IR P4→RGB P5 的红外输入。','',
    '| 方案 | 总体 COCO AP | 火焰 AP | 人员 AP |','|---|---:|---:|---:|','| 原始 | 44.16 | 38.03 | 50.29 |','| P5 IR 粗化，再恢复尺寸 | 44.17 | 37.88 | 50.45 |','| P5 IR 仅保留通道均值 | '+color('43.52','risk')+' | 37.78 | '+color('49.25','risk')+' |','',
    '- 改变 P5 输入后，P2–P4 的 Neck 和 Head 特征均发生变化，而直接 Fused P2–P4 不变。P5 信息确实通过 Neck 向较浅尺度传播。',
    '- 仅保留通道均值时，火焰净少检 26 个，人员净少检 19 个；仅用 P2 Head 评价仍出现相同净减少。',
    '- 粗化后总体 AP 基本不变，因此空间结构对检测有作用，但还没有证据证明原生网格的附加细节是收益的必要条件。','',
    '验证图：'+link(P5/'feature_propagation.png','跨尺度传播')+' · '+link(P5/'fixed_readability.png','固定探针')+' · '+link(P5/'detection_AP.png','检测结果')+'。','',
    '## 6. 阶段判断和后续安排','',
    '🟩 **已经得到的结论**：适当的部分跨层具有检测提升潜力；不同模态、层级与目标的空间/类别信息各有差异；P5 红外空间信息可通过 Neck 参与 P2 等较浅尺度检测。','',
    '🟩 **三组补跑已完成**：真实模型及 best.pt 前向连线均通过校验，十四组可比较。单 P2 极小人员 AP 从 C 的 28.53% 提升至 30.19%，但总体 AP 下降；P2＋P4 极小人员 AP 32.65%，同时火焰 AP 回退；P2＋P5 总体 42.57%。三组在 P2 目标区域的空间响应波动增加比例显著高于背景。真正 P2＋P3＋P5 仍为最优布局候选。','',
    '🟨 **待验证**：各层空间信息对检测的因果贡献、方案的跨种子稳定性与独立场景的适用范围。暂不新增其他大型布局。','',
    '1. 三组补跑及统一复评已完成。','2. 优先利用真实单 P2 模型验证极小人员的有效空间线索，开展目标区域与邻近背景区域的固定权重干预。','3. 利用已完成的单 P3 研究火焰/人员取舍，结合P2＋P4、P2＋P5结果分析搭配差异。','4. 最终选择 C、E 和优势跨层布局进行多种子复核，并报告平均 AP、标准差及适用边界。','',
    '补跑的完整分析：'+link(RUNS/'temporal_cross3_fixed_diagnostics/summary/analysis.md','三组及十四组统一分析报告')+'。','',
    '> 本文件是当前时点的实验记录；进行中的 VAL 数值仅用于观察训练进程，最终比较使用 VAL 选模后的 TEST 复评数据。')
DEST.write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(DEST)

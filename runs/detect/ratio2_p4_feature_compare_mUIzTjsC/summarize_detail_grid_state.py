"""Summarize conditional detail/grid/parameter-state contrasts without assigning causal shares."""
import csv,json,sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

folder=Path(sys.argv[1])
result=json.loads((folder/"summary.json").read_text())
data=pd.read_csv(folder/"paired_target_positions.csv")
for c in ("low33","lost53","fire69","detected"):
    data[c]=data[c].astype(str).eq("True")
counts=pd.read_csv(folder/"frame_counts.csv").groupby("cell").sum(numeric_only=True)
cohorts={
 "all_person":lambda d:d["class"].eq("person"),
 "video2_person":lambda d:d["class"].eq("person")&d.video.eq("video2"),
 "other_video_person":lambda d:d["class"].eq("person")&~d.video.eq("video2"),
 "short_lt16_person":lambda d:d["class"].eq("person")&(d.short_edge<16),
 "low33":lambda d:d.low33,"low33_video2":lambda d:d.low33&d.video.eq("video2"),
 "lost53":lambda d:d.lost53,"fire69":lambda d:d.fire69,"all_fire":lambda d:d["class"].eq("fire"),
}
edges={
 "R1_detail":("R1_Hh","R1_Hl"),"R1_grid_path":("R1_Hl","R1_Ll"),
 "A_detail":("A_Hh","A_Hl"),"A_grid_path":("A_Hl","A_Ll"),
 "parameters_Hh":("R1_Hh","A_Hh"),"parameters_Hl":("R1_Hl","A_Hl"),
 "parameters_Ll":("R1_Ll","A_Ll"),"total_native":("R1_Hh","A_Ll"),
}
contrasts,interactions,target_pairs=[],[],[]
state={}
key=["image_id","target_index"]
for reference in ("R1","A"):
 d=data[data.reference.eq(reference)]
 meta=d[d.cell.eq("R1_Hh")].set_index(key)
 tables={v:d.pivot(index=key,columns="cell",values=v) for v in ("score","iou","detected","best_qualified_score","qualified_raw_boxes","anchor")}
 state[reference]=(meta,tables)
 for cohort,pick in cohorts.items():
  selected=meta.index[pick(meta)]
  if not len(selected): continue
  for name,(left,right) in edges.items():
   a,b=tables["score"].loc[selected,left],tables["score"].loc[selected,right]
   ia,ib=tables["iou"].loc[selected,left],tables["iou"].loc[selected,right]
   ha,hb=tables["detected"].loc[selected,left],tables["detected"].loc[selected,right]
   q=(ia>=.5)&(ib>=.5)
   contrasts.append(dict(reference=reference,cohort=cohort,effect=name,left=left,right=right,targets=len(selected),
     detected_left=int(ha.sum()),detected_right=int(hb.sum()),lost=int((ha&~hb).sum()),gained=int((~ha&hb).sum()),
     median_paired_score_delta=float((b-a).median()),score_decreased=int((b<a).sum()),
     median_paired_iou_delta=float((ib-ia).median()),both_qualified=int(q.sum()),
     median_score_delta_both_qualified=float((b-a)[q].median()) if q.any() else None,
     crossed_below_iou50=int(((ia>=.5)&(ib<.5)).sum())))
   if cohort=="lost53":
    for identity in selected:
     row=meta.loc[identity]
     qualified=tables["qualified_raw_boxes"].at[identity,right]>0
     qualified_score=tables["best_qualified_score"].at[identity,right]
     reason="detected" if hb.at[identity] else "no_qualified_raw_box" if not qualified else "qualified_box_low_score" if qualified_score<.2510126531124115 else "qualified_above_threshold_not_finally_matched"
     target_pairs.append(dict(reference=reference,effect=name,rgb=row.rgb,target_index=int(identity[1]),
       low33=bool(row.low33),video=row.video,left=left,right=right,
       score_left=float(a.at[identity]),score_right=float(b.at[identity]),
       iou_left=float(ia.at[identity]),iou_right=float(ib.at[identity]),
       detected_left=bool(ha.at[identity]),detected_right=bool(hb.at[identity]),right_failure=reason))
  for name,u,v in (("detail_by_parameter_interaction",("A_Hh","A_Hl"),("R1_Hh","R1_Hl")),
                   ("grid_by_parameter_interaction",("A_Hl","A_Ll"),("R1_Hl","R1_Ll"))):
   x=(tables["score"].loc[selected,u[1]]-tables["score"].loc[selected,u[0]])-(tables["score"].loc[selected,v[1]]-tables["score"].loc[selected,v[0]])
   interactions.append(dict(reference=reference,cohort=cohort,interaction=name,targets=len(selected),
       median_paired_difference_of_effects=float(x.median()),positive=int((x>0).sum()),negative=int((x<0).sum())))
 # Validate exact per-target closure along three legal orders.
 score=tables["score"]
 paths=(("R1_Hh","R1_Hl","R1_Ll","A_Ll"),("R1_Hh","R1_Hl","A_Hl","A_Ll"),("R1_Hh","A_Hh","A_Hl","A_Ll"))
 for p in paths:
  terms=sum(score[p[i+1]]-score[p[i]] for i in range(3))
  if float((terms-(score["A_Ll"]-score["R1_Hh"])).abs().max())>1e-12:
   raise RuntimeError("Conditional path arithmetic failed")
pd.DataFrame(contrasts).to_csv(folder/"conditional_effects.csv",index=False,encoding="utf-8-sig")
pd.DataFrame(interactions).to_csv(folder/"interactions.csv",index=False,encoding="utf-8-sig")
pd.DataFrame(target_pairs).to_csv(folder/"person53_paired_edges.csv",index=False,encoding="utf-8-sig")

lines=[]
def log(s):
 lines.append(s)
log("输入细节、IR执行网格、训练后参数状态：六格冻结对照结果日志")
log("【先读结论】")
lookup={(r["cell"],r["class"],r["cohort"]):r["detected"] for r in result["cells"]}
h=lambda cell,cohort="all":lookup.get((cell,"person",cohort))
if h("R1_Hh","low33") is not None:
 log(f"1. 仅降低输入细节不能解释全部原模型损失。固定R1参数和细网格，原33低分人员检出 {h('R1_Hh','low33')}→{h('R1_Hl','low33')}。")
 c=next(r for r in contrasts if r["reference"]=="R1" and r["cohort"]=="low33" and r["effect"]=="R1_grid_path")
 log(f"2. 同份低分辨率信息，R1参数从细网格切粗网格，33人检出 {h('R1_Hl','low33')}→{h('R1_Ll','low33')}。同一R1参考位置有{c['both_qualified']}人两端IoU均≥0.5，其分数变化中位{c['median_score_delta_both_qualified']:.4f}；不只有定位变化。")
 log(f"3. 全TEST人员，R1参数细→粗 {h('R1_Hl')}→{h('R1_Ll')}；A参数细→粗 {h('A_Hl')}→{h('A_Ll')}。同是粗网格换A参数 {h('R1_Ll')}→{h('A_Ll')}。训练后参数对本身执行路径的适应不能忽略。")
 log(f"4. A恢复高细节和细网格，原33人仅检出{h('A_Hh','low33')}；恢复输入/网格不足以复原R1。细网格下换A参数会损害表现，但不能据此推断A训练普遍有害。")
log("5. 已测出三类条件效应及网格×参数交互。改变比较顺序会改变分摊，不把某条路径的阶段净变化当作三个独立损失来源。")
log("6. 网格路径还联动有效感受野、插值和对齐；参数对照包含全部学习权重与折叠BN状态，未单独识别初始化、训练适应及优化随机性。")
log("7. 33人按历史A低分漏检选出，是机制追踪组。同步报告全TEST，不将该组比例当作总体结论。本轮是固定阈值诊断，没有新增COCO AP排名。")
log("8. 若继续追问训练为何形成这种适应，需要共同初始化、固定配方的细/粗网格配对重训及多种子。本轮没有启动训练；无需额外看图确认这些数值结论。")
log("")
log("生成时间 "+datetime.now(ZoneInfo("Asia/Shanghai")).isoformat())
log("结果目录 "+str(folder))
log("Hh=R1原读图细节+细网格；Hl=A真实CV2降采样/量化输入+细网格；Ll=同份低分辨率信息+粗网格。")
log("参数状态R1/A均严格装入同一网络结构；BN训练状态折叠在权重中。")
log("固定阈值 "+json.dumps(result["manifest"]["fixed_thresholds"],ensure_ascii=False))
log("low33来自原同阈值低分人员；lost53/fire69来自历史等误报损失集合。本次共同阈值下A可能检出后两集合中的一部分，不能混为同一筛选口径。")
log("")
log("【验收】"+json.dumps({k:result["manifest"][k] for k in ("frames","common_parameter_schema_keys","common_architecture_R1_raw_max_error","max_IR_input_control_error","max_within_state_RGB_P2_error")},ensure_ascii=False))
log("参数状态全程不变 "+str(result["manifest"]["initial_state_sha256"]==result["manifest"]["final_state_sha256"]))
log("原归档端点命中差异 "+json.dumps(result["manifest"]["native_reproduction_differences"],ensure_ascii=False))
log("")
for cohort in ("all_person","all_fire","low33","low33_video2","lost53","fire69"):
 meta,tables=state["R1"]
 selected=meta.index[cohorts[cohort](meta)]
 if not len(selected):continue
 log(f"【同一阈值检出；{cohort}，{len(selected)}目标】")
 for cell in tables["detected"].columns:
  n=int(tables["detected"].loc[selected,cell].sum())
  scores=tables["score"].loc[selected,cell]
  overlap=tables["iou"].loc[selected,cell]
  fp=int(counts.loc[cell,"person_fp" if cohort not in ("fire69","all_fire") else "fire_fp"])
  log(f"{cell}: 检出 {n}/{len(selected)}；同R1参考位置score中位 {scores.median():.6f}，IoU中位 {overlap.median():.6f}；该类全TEST FP {fp}")
 log("")
log("【33人：完整NMS后未命中的候选原因】")
failure_rows=[]
for cell in ("R1_Hh","R1_Hl","R1_Ll","A_Hh","A_Hl","A_Ll"):
 d=data[data.reference.eq("R1")&data.low33&data.cell.eq(cell)]
 missed=~d.detected
 no_box=missed&d.qualified_raw_boxes.eq(0)
 low_score=missed&d.qualified_raw_boxes.gt(0)&d.best_qualified_score.lt(result["manifest"]["fixed_thresholds"]["person"])
 other=missed&~no_box&~low_score
 row=dict(cell=cell,targets=len(d),detected=int(d.detected.sum()),no_qualified_raw_box=int(no_box.sum()),qualified_box_low_score=int(low_score.sum()),qualified_above_threshold_not_finally_matched=int(other.sum()))
 failure_rows.append(row)
 log(json.dumps(row,ensure_ascii=False))
pd.DataFrame(failure_rows).to_csv(folder/"low33_failure_breakdown.csv",index=False,encoding="utf-8-sig")
log("合格原始框指任意原始候选IoU≥0.5；有合格高分框而未命中还可能涉及类别选择、NMS和一对一匹配，不一律称为NMS压掉。")
log("")
log("【33人：同一参考位置、两端框均合格时的打分变化】")
for r in contrasts:
 if r["cohort"]=="low33":
  log(json.dumps(r,ensure_ascii=False))
log("")
log("【交互项：低分33人】")
for r in interactions:
 if r["cohort"]=="low33":
  log(json.dumps(r,ensure_ascii=False))
log("")
meta,tables=state["R1"]
selected=meta.index[meta.low33]
n={c:int(tables["detected"].loc[selected,c].sum()) for c in tables["detected"]}
for name,path in (("先细节→网格→参数",("R1_Hh","R1_Hl","R1_Ll","A_Ll")),
                  ("先细节→参数→网格",("R1_Hh","R1_Hl","A_Hl","A_Ll")),
                  ("先参数→细节→网格",("R1_Hh","A_Hh","A_Hl","A_Ll"))):
 log(name+"；各阶段检出 "+" → ".join(str(n[c]) for c in path)+"；条件净变化 "+str([n[path[i+1]]-n[path[i]] for i in range(3)]))
log("")
log("【等误报预算补充（TEST诊断，非主结论）】")
for label,values in result["equal_fp"].items():
 for cell,point in values.items():
  log(label+" "+cell+" "+json.dumps({k:v for k,v in point.items() if k!="target_keys"},ensure_ascii=False))
log("预算上限人员270/火焰413，最低阈值0.25；部分火焰单元未达到预算，不称为六格严格等误报比较。")
log("")
log("【解释边界】")
for s in result["manifest"]["limits"]:
 log(s)
log("上述条件效应已分别测量，但交互使贡献依赖比较顺序，不能据此给三项唯一因果百分比。")
log("参数差异为两份归档学习后状态的作用；不能进一步确定是训练适应、初始化还是优化随机性。")
log("网格路径包含在RGB物理坐标下的有效感受野和插值/对齐变化，不是纯网格数量。")
log("当前没有因视觉不可读而需要用户确认的事项，数值/协议无法识别的部分也不能靠看图补足。")
(folder/"实验结果.log").write_text("\n".join(lines)+"\n",encoding="utf-8-sig")
print("\n".join(lines[:18]))
print("LOG",folder/"实验结果.log")

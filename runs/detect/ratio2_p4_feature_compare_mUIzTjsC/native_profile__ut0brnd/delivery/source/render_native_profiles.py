"""Render measured native-layer profiles and matched-capacity pair gains."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
folder=Path(sys.argv[1]).resolve();out=folder/"analysis"
models=json.loads((out/"summary.json").read_text())["groups"]
font=Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
if font.exists():
 from matplotlib import font_manager
 font_manager.fontManager.addfont(str(font))
 plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams["axes.unicode_minus"]=False
names={"A":"2∶1 全同层","P2P4_cross":"P2＋P4 跨层"}
levels=[f"RGB_P{i}" for i in range(2,6)]+[f"IR_P{i}" for i in range(1,6)]
cl=pd.read_csv(out/"class_profiles.csv");sp=pd.read_csv(out/"spatial_profiles.csv");de=pd.read_csv(out/"local_statistics_profiles.csv")
pairs=pd.read_csv(out/"pair_metrics.csv");selected=pd.read_csv(out/"VAL_selected_pairs.csv")
fig,axes=plt.subplots(len(models),3,figsize=(17,6.5*len(models)),squeeze=False)
panels=[(cl,"task","BA",["fire_background","person_background","fire_person"],["火焰/背景","人员/背景","火焰/人员"],"类别可读性：平衡准确率(%)",50,100),
 (sp[sp.context.eq("neighbor3x3")],"task","R2",["RGB_fine","RGB_coarse","IR_fine","IR_coarse"],["RGB细带","RGB粗带","IR细带","IR粗带"],"空间内容：邻域线性重建 R²",-0.2,1),
 (de,"task","extra_R2",["RGB_gradient_hist","RGB_band_energy","IR_gradient_hist","IR_band_energy"],["RGB方向统计","RGB频带能量","IR方向统计","IR频带能量"],"局部统计：控制类别/视频等后的额外 R²",-.1,.5)]
for row,model in enumerate(models):
 for col,(df,key,value,tasks,labels,title,vmin,vmax) in enumerate(panels):
  ax=axes[row,col];d=df[df.model.eq(model)&df.dimensions.eq(16)]
  matrix=d.pivot(index="layer",columns=key,values=value).reindex(index=levels,columns=tasks).to_numpy()
  im=ax.imshow(matrix,aspect="auto",vmin=vmin,vmax=vmax,cmap="YlGnBu" if col<2 else "RdBu")
  ax.set_xticks(range(len(tasks)),labels,rotation=22,ha="right")
  ax.set_yticks(range(len(levels)),[x.replace("_"," ") for x in levels]);ax.set_title(names[model]+"\n"+title)
  ax.axhline(3.5,color="white",linewidth=2)
  for y in range(len(levels)):
   for x in range(len(tasks)):
    val=matrix[y,x]
    ax.text(x,y,f"{val:.1f}" if col==0 else f"{val:.2f}",ha="center",va="center",fontsize=9,color="white" if (val>(vmin+.65*(vmax-vmin))) else "black")
  fig.colorbar(im,ax=ax,fraction=.035,pad=.02)
fig.suptitle("同一模型内的原生层信息对照（各读出统一16维，TRAIN拟合、VAL选设置）",fontsize=16,y=.99)
fig.text(.5,.015,"类别可读性不等于语义主导；梯度/频带统计不等于纯纹理。空间重建已去除ROI均值；P5取骨干输出、未含共享SPPF。",ha="center",fontsize=10)
fig.tight_layout(rect=[0,.04,1,.96]);fig.savefig(out/"01_原生层信息侧重.png",dpi=155);plt.close(fig)
fig,axes=plt.subplots(len(models),3,figsize=(17,5.3*len(models)),squeeze=False)
for row,model in enumerate(models):
 for col,(family,task,title) in enumerate([("category","fire_background","火焰/背景：联合读出增益(百分点)"),("spatial","RGB_fine","RGB细带重建：联合增益 ΔR²"),("spatial","IR_fine","IR细带重建：联合增益 ΔR²")]):
  ax=axes[row,col];d=pairs[pairs.model.eq(model)&pairs.dimensions.eq(16)&pairs.family.eq(family)&pairs.task.eq(task)]
  rgb=[f"RGB_P{i}" for i in range(2,6)];ir=[f"IR_P{i}" for i in range(1,6)]
  matrix=d.pivot(index="rgb",columns="ir",values="gain").reindex(index=rgb,columns=ir).to_numpy()
  vmax=max(float(np.abs(matrix).max()),.01)
  im=ax.imshow(matrix,aspect="auto",cmap="RdBu",norm=TwoSlopeNorm(vmin=-vmax,vcenter=0,vmax=vmax))
  ax.set_xticks(range(5),[x.replace("_"," ") for x in ir]);ax.set_yticks(range(4),[x.replace("_"," ") for x in rgb])
  ax.set_title(names[model]+"\n"+title)
  for y in range(4):
   for x in range(5):
    ax.text(x,y,f"{matrix[y,x]:+.2f}",ha="center",va="center",fontsize=10,color="white" if abs(matrix[y,x])>.65*vmax else "black")
  mark=selected[selected.model.eq(model)&selected.family.eq(family)&selected.task.eq(task)]
  if len(mark):
   r=mark.iloc[0];ax.add_patch(Rectangle((ir.index(r.ir)-.5,rgb.index(r.rgb)-.5),1,1,fill=False,edgecolor="black",linewidth=2))
  fig.colorbar(im,ax=ax,fraction=.035,pad=.02)
fig.suptitle("20种两路配对：相对更强单路的净增益（联合与单路均16维）",fontsize=16,y=.99)
fig.text(.5,.015,"黑框为该任务按VAL联合成绩选出的配对。探针净增益不等同于检测AP收益；相似度高也不等同于最适合融合。",ha="center",fontsize=10)
fig.tight_layout(rect=[0,.045,1,.95]);fig.savefig(out/"02_配对信息增益.png",dpi=155);plt.close(fig)
fig,axes=plt.subplots(len(models),2,figsize=(13,4.5*len(models)),squeeze=False)
for row,model in enumerate(models):
 for col,branch in enumerate(["RGB","IR"]):
  ax=axes[row,col];ll=[x for x in levels if x.startswith(branch)]
  for dim,ctx,value,label,style in [(8,"point","R2","8维逐点","o-"),(16,"point","R2","16维逐点","s-"),(16,"neighbor3x3","R2","16维＋邻域","^-"),(16,"point","shuffled_R2","16维空间打乱","x--")]:
   d=sp[sp.model.eq(model)&sp.dimensions.eq(dim)&sp.context.eq(ctx)&sp.task.eq(branch+"_fine")].set_index("layer")
   ax.plot(range(len(ll)),d.reindex(ll)[value],style,label=label)
  ax.axhline(0,color="gray",lw=.8);ax.set_xticks(range(len(ll)),[x.replace("_"," ") for x in ll]);ax.set_ylabel("本模态细带重建 R²");ax.set_title(names[model]+" · "+branch)
  ax.legend(fontsize=9);ax.grid(alpha=.2)
fig.suptitle("细空间信息的维数与读出控制",fontsize=16,y=.99)
fig.text(.5,.01,"空间打乱保留每个ROI/通道的值分布，测试原读出对位置的依赖。负R²表示该线性读出比零空间信号基准更差，不证明信息不存在。",ha="center",fontsize=9)
fig.tight_layout(rect=[0,.04,1,.96]);fig.savefig(out/"03_空间读出控制.png",dpi=155);plt.close(fig)
print("RENDERED",out)

# Exploratory contextual readouts: never call video identity "general semantics".
context_file=out/"context_profiles.csv"
conditional_file=out/"conditional_class_profiles.csv"
if context_file.exists() and conditional_file.exists():
 cv=pd.read_csv(context_file);cc=pd.read_csv(conditional_file)
 fig,axes=plt.subplots(len(models),2,figsize=(13,5.6*len(models)),squeeze=False)
 for row,model in enumerate(models):
  d=cc[cc.model.eq(model)&cc.dimensions.eq(16)]
  mat=d.pivot(index="layer",columns="task",values="BA").reindex(index=levels,columns=["fire_background","person_background","fire_person"]).to_numpy()
  ax=axes[row,0];im=ax.imshow(mat,aspect="auto",vmin=50,vmax=100,cmap="YlGnBu")
  ax.set_xticks(range(3),["火焰/背景","人员/背景","火焰/人员"]);ax.set_yticks(range(9),[x.replace("_"," ") for x in levels])
  ax.set_title(names[model]+"\n控制视频、尺寸、亮度后的类别读出(%)")
  for y in range(9):
   for x in range(3):ax.text(x,y,f"{mat[y,x]:.1f}",ha="center",va="center",fontsize=10,color="white" if mat[y,x]>85 else "black")
  fig.colorbar(im,ax=ax,fraction=.035)
  ax=axes[row,1]
  d=cv[cv.model.eq(model)&cv.dimensions.eq(16)&cv.population.eq("background_only")]
  mat=d.pivot(index="layer",columns="mode",values="macro_video_accuracy").reindex(index=levels,columns=["raw","class_size_brightness_residual"]).to_numpy()
  im=ax.imshow(mat,aspect="auto",vmin=12.5,vmax=100,cmap="YlGnBu")
  ax.set_xticks(range(2),["原始特征","控制类别/尺寸/亮度"]);ax.set_yticks(range(9),[x.replace("_"," ") for x in levels])
  ax.set_title(names[model]+"\n仅背景区域：8个视频来源可读性(%)，机会水平12.5%")
  for y in range(9):
   for x in range(2):ax.text(x,y,f"{mat[y,x]:.1f}",ha="center",va="center",fontsize=10)
  fig.colorbar(im,ax=ax,fraction=.035)
 fig.suptitle("类别读出与场景来源信息分开解释",fontsize=16,y=.99)
 fig.text(.5,.012,"视频来源包括相机、背景、光照等线索，不等于一般场景语义。残差化可能移除相关的有效信息，此处是探索性控制。",ha="center",fontsize=10)
 fig.tight_layout(rect=[0,.045,1,.95]);fig.savefig(out/"04_类别与场景读出.png",dpi=155);plt.close(fig)
replacements=[]
for model in models:
 for dim in [8,16]:
  for stage in range(2,6):
   old=f"IR_P{stage}";new=f"IR_P{stage-1}"
   row=dict(model=model,dimensions=dim,rgb_stage=f"RGB_P{stage}",same_layer_source=old,cross_layer_source=new,
    rgb_stride=2**stage,cross_IR_stride_in_RGB=2**stage,same_IR_stride_in_RGB=2**(stage+1))
   for task in ["fire_background","person_background","fire_person"]:
    for tag,layer in [("same",old),("cross",new)]:
     row[tag+"_"+task]=float(cl[cl.model.eq(model)&cl.dimensions.eq(dim)&cl.layer.eq(layer)&cl.task.eq(task)].iloc[0].BA)
   ctx="neighbor3x3" if dim==16 else "point"
   for task in ["IR_fine","IR_coarse"]:
    for tag,layer in [("same",old),("cross",new)]:
     row[tag+"_"+task]=float(sp[sp.model.eq(model)&sp.dimensions.eq(dim)&sp.layer.eq(layer)&sp.task.eq(task)&sp.context.eq(ctx)].iloc[0].R2)
   replacements.append(row)
pd.DataFrame(replacements).to_csv(out/"native_source_replacement_profiles.csv",index=False,encoding="utf-8-sig")
print("CONTEXT_PLOT_AND_REPLACEMENT_TABLE_READY")

# Capacity example at the finest physically matched pair.
capacity_file=out/"joint32_capacity_control.csv"
if capacity_file.exists():
 cap=pd.read_csv(capacity_file)
 fig,axes=plt.subplots(len(models),3,figsize=(17,4.9*len(models)),squeeze=False)
 for row,model in enumerate(models):
  j16=pairs[pairs.model.eq(model)&pairs.dimensions.eq(16)&pairs.rgb.eq("RGB_P2")&pairs.ir.eq("IR_P1")]
  j32=cap[cap.model.eq(model)&cap.rgb.eq("RGB_P2")&cap.ir.eq("IR_P1")]
  tasks=["fire_background","person_background","fire_person"]
  a=j16[j16.family.eq("category")].set_index("task").reindex(tasks)
  b=j32[j32.family.eq("category")].set_index("task").reindex(tasks)
  x=np.arange(3);ax=axes[row,0]
  ax.bar(x-.18,a.gain,.36,label="联合压至16维");ax.bar(x+.18,b.gain,.36,label="联合保留32维")
  ax.set_xticks(x,["火焰/背景","人员/背景","火焰/人员"]);ax.set_ylabel("相对更强16维单路的百分点变化");ax.axhline(0,color="gray",lw=.8);ax.legend(fontsize=9)
  ax.set_title(names[model]+"\nRGB P2＋IR P1：类别读出")
  tasks=["RGB_fine","IR_fine"]
  a=j16[j16.family.eq("spatial")].set_index("task").reindex(tasks)
  b=j32[j32.family.eq("spatial")].set_index("task").reindex(tasks)
  ax=axes[row,1];x=np.arange(2)
  for n,(values,label) in enumerate([(b.RGB,"RGB单路16维"),(b.IR,"IR单路16维"),(a.JOINT,"联合压至16维"),(b.JOINT,"联合保留32维")]):
   ax.bar(x+(n-1.5)*.19,values,.19,label=label)
  ax.set_xticks(x,["RGB细带","IR细带"]);ax.set_ylabel("线性空间重建R²");ax.legend(fontsize=8);ax.set_title(names[model]+"\n两路各自的空间内容")
  ax=axes[row,2]
  a=j16[j16.family.eq("spatial")]
  r=j32[j32.family.eq("spatial_multi_target")].iloc[0]
  values=[r.RGB,r.IR,a.JOINT.mean(),r.JOINT]
  ax.bar(range(4),values,color=["tab:blue","tab:orange","tab:red","tab:green"])
  ax.set_xticks(range(4),["RGB16","IR16","联合16","联合32"]);ax.set_ylabel("四个空间重建任务的平均R²")
  for i,v in enumerate(values):ax.text(i,v+.01,f"{v:.3f}",ha="center")
  ax.set_title(names[model]+"\n同时保留两种模态的内容")
 fig.suptitle("配对结论须区分信息可利用潜力与固定容量收益",fontsize=16,y=.99)
 fig.text(.5,.012,"联合32维比16维单路容量更大；其改善不证明同预算互补增强，更不等于检测AP提升。四任务平均是补充的内容覆盖指标。",ha="center",fontsize=10)
 fig.tight_layout(rect=[0,.045,1,.95]);fig.savefig(out/"05_联合容量控制.png",dpi=155);plt.close(fig)
 print("CAPACITY_FIGURE_READY")

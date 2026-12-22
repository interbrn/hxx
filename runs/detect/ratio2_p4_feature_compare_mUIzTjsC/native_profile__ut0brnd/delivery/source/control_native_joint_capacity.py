"""Extra-capacity joint readout control; it is not a matched-budget fusion test."""
import sys,json,csv
from pathlib import Path
import numpy as np
from analyze_native_layers import pca_fit,classifier,class_boot,interval,reconstruction,agg_ci,TASKS,BANDS,save_json
from profile_native_layers import read_rows,LEVELS
folder=Path(sys.argv[1]).resolve();out=folder/"analysis"
manifest=json.loads((folder/"manifest.json").read_text())
rows0={s:read_rows(folder/f"{s}_regions.csv") for s in ("train","val","test")}
keep={s:np.array([r["sample"] for r in rr]) for s,rr in rows0.items()}
rows={s:[r for r in rr if r["sample"]] for s,rr in rows0.items()}
labels={s:np.array([r["label"] for r in rr]) for s,rr in rows.items()}
targets={}
for s in rows:
 z=np.load(folder/f"{s}_image_targets.npz");targets[s]={k:z[k][keep[s]] for k in z.files}
videos=sorted({r["video"] for r in rows["train"]});ix=np.array([videos.index(r["video"]) for r in rows["test"]])
draws=np.random.default_rng(101).multinomial(len(videos),np.ones(len(videos))/len(videos),size=2000)
import pandas as pd
primary=pd.read_csv(out/"spatial_profiles.csv");previous_pairs=pd.read_csv(out/"pair_metrics.csv")
results=[];reproduction=[]
for model in manifest["groups"]:
 means={};maps={};cls={};sp={}
 for layer in LEVELS:
  a={s:np.load(folder/model/s/f"{layer}.mean.npy")[keep[s]] for s in rows}
  transform=pca_fit(a["train"],16);means[layer]={s:transform(v) for s,v in a.items()}
  a={s:np.load(folder/model/s/f"{layer}.spatial.npy",mmap_mode="r")[keep[s]].transpose(0,2,3,1) for s in rows}
  a={s:v-v.mean((1,2),keepdims=True) for s,v in a.items()}
  transform=pca_fit(a["train"].reshape(-1,a["train"].shape[-1]),16);maps[layer]={s:transform(v) for s,v in a.items()}
  cls[layer]={task:classifier(means[layer],labels,task) for task in TASKS}
  err,den,_,_=reconstruction(maps[layer],targets);sp[layer]=(err,den)
  now=np.array([1-float(err["test"][:,k].sum()/den["test"][:,k].sum()) for k in range(4)])
  old=primary[primary.model.eq(model)&primary.layer.eq(layer)&primary.dimensions.eq(16)&primary.context.eq("point")].set_index("task").reindex(BANDS).R2.to_numpy()
  diff=float(np.abs(now-old).max())
  if diff>1e-7:raise RuntimeError(f"Single-layer reconstruction mismatch {model}/{layer}: diff={diff}, new={now.tolist()}, archived={old.tolist()}")
  reproduction.append(dict(model=model,layer=layer,max_R2_difference=diff))
 for rgb in [f"RGB_P{i}" for i in range(2,6)]:
  for ir in [f"IR_P{i}" for i in range(1,6)]:
   joint={s:np.column_stack((means[rgb][s],means[ir][s])) for s in rows}
   for task in TASKS:
    metric,pred,mask,y=classifier(joint,labels,task)
    jb,valid=class_boot(y,pred[mask],ix[mask],draws)
    ar=cls[rgb][task];ai=cls[ir][task]
    rb,_=class_boot(y,ar[1][mask],ix[mask],draws);ib,_=class_boot(y,ai[1][mask],ix[mask],draws)
    lo,hi=interval(100*(jb-np.maximum(rb,ib)))
    r=100*ar[0]["ba"];i=100*ai[0]["ba"];j=100*metric["ba"]
    results.append(dict(model=model,rgb=rgb,ir=ir,dimensions=32,family="category",task=task,RGB=r,IR=i,JOINT=j,gain=j-max(r,i),VAL_JOINT=100*metric["val_ba"],video_CI_low=lo,video_CI_high=hi))
   joined={s:np.concatenate((maps[rgb][s],maps[ir][s]),axis=-1) for s in rows}
   err,den,_,_=reconstruction(joined,targets)
   er=sp[rgb][0];ei=sp[ir][0]
   rb=1-agg_ci(er["test"],den["test"],ix,draws);ib=1-agg_ci(ei["test"],den["test"],ix,draws);jb=1-agg_ci(err["test"],den["test"],ix,draws)
   r=1-er["test"].sum(0)/den["test"].sum(0);i=1-ei["test"].sum(0)/den["test"].sum(0);j=1-err["test"].sum(0)/den["test"].sum(0)
   for k,band in enumerate(BANDS):
    lo,hi=interval(jb[:,k]-np.maximum(rb[:,k],ib[:,k]))
    results.append(dict(model=model,rgb=rgb,ir=ir,dimensions=32,family="spatial",task=band,RGB=float(r[k]),IR=float(i[k]),JOINT=float(j[k]),gain=float(j[k]-max(r[k],i[k])),VAL_JOINT=1-float(err["val"][:,k].sum()/den["val"][:,k].sum()),video_CI_low=lo,video_CI_high=hi))
   lo,hi=interval(jb.mean(1)-np.maximum(rb.mean(1),ib.mean(1)))
   results.append(dict(model=model,rgb=rgb,ir=ir,dimensions=32,family="spatial_multi_target",task="four_band_mean_R2",RGB=float(r.mean()),IR=float(i.mean()),JOINT=float(j.mean()),gain=float(j.mean()-max(r.mean(),i.mean())),VAL_JOINT="",video_CI_low=lo,video_CI_high=hi))
   print(model,rgb,ir,"JOINT32 complete",flush=True)
for name,values in (("joint32_capacity_control.csv",results),("joint32_reproduction.csv",reproduction)):
 with (out/name).open("w",encoding="utf-8-sig",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
save_json(out/"joint32_control_manifest.json",dict(source=str(folder),rows=len(results),dimensions=32,single_dimensions=16,exploratory=True,
 reason="Separate accessible two-modality information from loss caused by PCA compressing a32D concatenation back to16D.",
 limits="Joint32 has extra readout capacity; net gains are accessibility potential, not proof of matched-budget synergy, trained fusion gains, or detector AP. Four-band mean score is an explicitly post-hoc multi-target coverage summary."))
print("JOINT32_CONTROL_COMPLETE",out)

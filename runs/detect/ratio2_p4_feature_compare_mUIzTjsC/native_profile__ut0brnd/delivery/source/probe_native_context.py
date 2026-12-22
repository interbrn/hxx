"""Exploratory scene/category controls added after native profile inspection.
Video-origin readability is not claimed to be general semantic understanding.
"""
import sys,json,csv
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from analyze_native_layers import pca_fit,fit_multi,classifier,class_boot,interval,TASKS
from profile_native_layers import read_rows,LEVELS,save_json
folder=Path(sys.argv[1]).resolve();out=folder/"analysis";out.mkdir(exist_ok=True)
manifest=json.loads((folder/"manifest.json").read_text())
rows0={s:read_rows(folder/f"{s}_regions.csv") for s in ("train","val","test")}
masks={s:np.array([r["sample"] for r in rr]) for s,rr in rows0.items()}
rows={s:[r for r in rr if r["sample"]] for s,rr in rows0.items()}
videos=sorted({r["video"] for r in rows["train"]});count=len(videos)
label={s:np.array([r["label"] for r in rr]) for s,rr in rows.items()}
video={s:np.array([videos.index(r["video"]) for r in rr]) for s,rr in rows.items()}
nuis_class={};nuis_video={}
for s,rr in rows.items():
 z=np.load(folder/f"{s}_image_targets.npz")
 w=np.array([r["x2"]-r["x1"] for r in rr]);h=np.array([r["y2"]-r["y1"] for r in rr])
 common=np.column_stack((np.log(w.clip(1)),np.log(h.clip(1)),z["brightness"][masks[s]]))
 nuis_class[s]=np.column_stack((np.eye(count)[video[s]],common))
 nuis_video[s]=np.column_stack((np.eye(3)[label[s]],common))
draws=np.random.default_rng(101).multinomial(count,np.ones(count)/count,size=2000)
def balanced_video(x,y,alpha):
 weights=1/np.bincount(y,minlength=count)[y];weights/=weights.sum()
 mean=weights@x;scale=np.sqrt(weights@((x-mean)**2)).clip(1e-5)
 a=np.column_stack(((x-mean)/scale,np.ones(len(x))))
 p=np.eye(a.shape[1])*alpha;p[-1,-1]=0
 coef=solve(a.T@(weights[:,None]*a)+p,a.T@(weights[:,None]*np.eye(count)[y]),assume_a="pos")
 return lambda z:np.argmax(((z-mean)/scale)@coef[:-1]+coef[-1],axis=1)
def macro(y,p):
 values=[float((p[y==c]==c).mean()) for c in range(count) if (y==c).any()]
 return float(np.mean(values)),values
contexts=[];categories=[]
for model in manifest["groups"]:
 for layer in LEVELS:
  raw={s:np.load(folder/model/s/f"{layer}.mean.npy")[masks[s]].astype(np.float64) for s in rows}
  transform=pca_fit(raw["train"],16);features={s:transform(x) for s,x in raw.items()}
  for dim in (8,16):
   x={s:a[:,:dim] for s,a in features.items()}
   cf,_=fit_multi(nuis_class["train"],x["train"],nuis_class["val"],x["val"])
   residual_class={s:a-cf(nuis_class[s]) for s,a in x.items()}
   for task in TASKS:
    metric,pred,keep,y=classifier(residual_class,label,task)
    boot,_=class_boot(y,pred[keep],video["test"][keep],draws);lo,hi=interval(100*boot)
    categories.append(dict(model=model,layer=layer,dimensions=dim,task=task,BA=100*metric["ba"],VAL_BA=100*metric["val_ba"],AUC=metric["auc"],video_CI_low=lo,video_CI_high=hi))
   vf,_=fit_multi(nuis_video["train"],x["train"],nuis_video["val"],x["val"])
   residual_video={s:a-vf(nuis_video[s]) for s,a in x.items()}
   for mode,data in (("raw",x),("class_size_brightness_residual",residual_video)):
    for population in ("all","background_only"):
     keep={s:np.ones(len(rows[s]),bool) if population=="all" else label[s]==2 for s in rows}
     candidates=[]
     for alpha in (.001,.01,.1,1.):
      f=balanced_video(data["train"][keep["train"]],video["train"][keep["train"]],alpha)
      acc,_=macro(video["val"][keep["val"]],f(data["val"][keep["val"]]))
      candidates.append((acc,alpha,f))
     vacc,alpha,f=max(candidates,key=lambda t:t[0])
     y=video["test"][keep["test"]];pred=f(data["test"][keep["test"]]);score,per=macro(y,pred)
     if len(per)!=count:raise RuntimeError("Missing evaluation video")
     boot=draws@np.array(per)/count;lo,hi=interval(100*boot)
     contexts.append(dict(model=model,layer=layer,dimensions=dim,mode=mode,population=population,macro_video_accuracy=100*score,VAL_macro_accuracy=100*vacc,video_CI_low=lo,video_CI_high=hi,chance=100/count,alpha=alpha,n=len(y)))
  print(model,layer,"context/category controls done",flush=True)
for name,values in (("context_profiles.csv",contexts),("conditional_class_profiles.csv",categories)):
 with (out/name).open("w",encoding="utf-8-sig",newline="") as f:
  writer=csv.DictWriter(f,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
save_json(out/"context_control_manifest.json",dict(groups=manifest["groups"],video_ids=videos,dimensions=[8,16],
 exploratory=True,motivation="Check scene-origin information and nuisance-conditioned class readability after the main model's deep-layer class scores were not monotone.",
 methods="Same TRAIN-only16D PCA. For class residual probes remove TRAIN-fitted video identity, log ROI size and input mean brightness. For video-origin residual probes remove GT category, log ROI size and brightness. Penalties choose VAL macro accuracy.",
 limits="Video identity is source/scene information including camera/background/illumination, not general scene semantics. Residualization may remove valid correlated task signal; diagnostic only. Current TRAIN/VAL/TEST share video identities by design for this readability question, not a new cross-video generalization test."))
print("CONTEXT_CONTROLS_COMPLETE",out)

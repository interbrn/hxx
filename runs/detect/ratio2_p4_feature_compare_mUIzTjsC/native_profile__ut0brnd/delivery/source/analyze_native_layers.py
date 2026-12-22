"""Quantify class, local-statistic and spatial-band readability in native layers.
All transforms fit TRAIN; penalties selected on VAL; TEST only reports outcomes.
"""
import argparse,csv,json,sys,hashlib
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from scipy.linalg import solve,eigh
from scipy.stats import rankdata
BASE=Path(__file__).parent
sys.path[:0]=[str(BASE),str(BASE.parents[2])]
from profile_native_layers import read_rows,save_json,LEVELS
SPLITS=("train","val","test")
TASKS={"fire_background":(0,2),"person_background":(1,2),"fire_person":(0,1)}
BANDS=("RGB_fine","RGB_coarse","IR_fine","IR_coarse")
DESC={"RGB_gradient_hist":slice(0,8),"RGB_band_energy":slice(8,10),
      "IR_gradient_hist":slice(10,18),"IR_band_energy":slice(18,20)}
ALPHAS=(.001,.01,.1,1.)
BOOT=2000

def log(s):print(datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()+" "+str(s),flush=True)
def csvout(p,rows):
 if not rows:return
 with Path(p).open("w",encoding="utf-8-sig",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def pca_fit(x,d=16):
 x=np.asarray(x,dtype=np.float64);mean=x.mean(0);scale=x.std(0).clip(1e-5)
 z=(x-mean)/scale;c=z.T@z/len(z)
 _,v=eigh(c,subset_by_index=(len(c)-d,len(c)-1))
 basis=v[:,::-1]
 return lambda a:((a-mean)/scale@basis).astype(np.float32)
def ridge_candidates(x,y):
 x=np.asarray(x,np.float64);y=np.asarray(y,np.float64)
 mean=x.mean(0);scale=x.std(0).clip(1e-5)
 ym=y.mean(0);ys=y.std(0).clip(1e-5)
 z=np.column_stack(((x-mean)/scale,np.ones(len(x))))
 yy=(y-ym)/ys;g=z.T@z/len(z);b=z.T@yy/len(z)
 models=[]
 for alpha in ALPHAS:
  penalty=np.eye(g.shape[0])*alpha;penalty[-1,-1]=0
  w=solve(g+penalty,b,assume_a="pos")
  def predict(a,w=w):
   return (((np.asarray(a)-mean)/scale)@w[:-1]+w[-1])*ys+ym
  models.append(predict)
 return models
def fit_multi(x,y,v,vy):
 candidates=ridge_candidates(x,y);pred=np.stack([f(v) for f in candidates])
 choice=np.argmin(np.mean((pred-vy[None])**2,axis=1),axis=0)
 def prediction(a):
  out=np.stack([f(a) for f in candidates])
  return out[choice,:,np.arange(out.shape[-1])].T
 return prediction,[ALPHAS[i] for i in choice]
def fit_binary(x,y,alpha):
 x=np.asarray(x,np.float64);weights=1/np.bincount(y,minlength=2)[y];weights/=weights.sum()
 mean=weights@x;scale=np.sqrt(weights@((x-mean)**2)).clip(1e-5)
 z=np.column_stack(((x-mean)/scale,np.ones(len(x))))
 penalty=np.eye(z.shape[1])*alpha;penalty[-1,-1]=0
 w=solve(z.T@(z*weights[:,None])+penalty,z.T@((y*2-1)*weights),assume_a="pos")
 return lambda a:(a-mean)/scale@w[:-1]+w[-1]
def ba(y,p,weights=None):
 if weights is None:return .5*((p[y==0]==0).mean()+(p[y==1]==1).mean())
 return .5*sum(np.sum(weights*(y==i)*(p==i))/np.sum(weights*(y==i)) for i in (0,1))
def classifier(x,labels,task):
 left,right=TASKS[task];keep={s:np.isin(labels[s],[left,right]) for s in SPLITS}
 y={s:(labels[s][keep[s]]==right).astype(int) for s in SPLITS}
 if any(len(np.unique(v))!=2 for v in y.values()):raise RuntimeError("Missing class")
 candidates=[]
 for alpha in ALPHAS:
  f=fit_binary(x["train"][keep["train"]],y["train"],alpha)
  candidates.append((ba(y["val"],(f(x["val"][keep["val"]])>=0).astype(int)),alpha,f))
 val,alpha,f=max(candidates,key=lambda t:t[0])
 scores=f(x["test"]);pred=(scores>=0).astype(int);test_y=y["test"]
 selected=scores[keep["test"]];n0,n1=np.bincount(test_y,minlength=2)
 auc=(rankdata(selected)[test_y==1].sum()-n1*(n1+1)/2)/(n0*n1)
 return dict(ba=float(ba(test_y,pred[keep["test"]])),auc=float(auc),val_ba=float(val),alpha=alpha),pred,keep["test"],test_y
def class_boot(y,p,ix,draws):
 num=np.stack([np.bincount(ix,weights=(y==c)*(p==c),minlength=draws.shape[1]) for c in (0,1)])
 den=np.stack([np.bincount(ix,weights=y==c,minlength=draws.shape[1]) for c in (0,1)])
 counts=draws@den.T;sums=draws@num.T;valid=(counts>0).all(1)
 return np.mean(sums[valid]/counts[valid],axis=1),valid
def interval(v):return [float(x) for x in np.percentile(v,[2.5,97.5])]
def point_features(z,neighbors=False):
 if not neighbors:return z.reshape(-1,z.shape[-1])
 padded=np.pad(z,((0,0),(1,1),(1,1),(0,0)),mode="edge")
 return np.concatenate([padded[:,dy:dy+8,dx:dx+8] for dy in range(3) for dx in range(3)],axis=-1).reshape(-1,z.shape[-1]*9)
def residual_maps(y):return y-y.mean((2,3),keepdims=True)
def reconstruction(z,target,shuffle_seed=271,neighbors=False):
 y={s:residual_maps(target[s]["bands"]).transpose(0,2,3,1) for s in SPLITS}
 x={s:point_features(z[s],neighbors) for s in SPLITS}
 idx=np.arange(len(x["train"]))
 if len(idx)>60000:idx=np.random.default_rng(123).choice(idx,60000,replace=False)
 f,alpha=fit_multi(x["train"][idx],y["train"].reshape(-1,4)[idx],x["val"],y["val"].reshape(-1,4))
 pred={s:f(x[s]).reshape(y[s].shape) for s in ("val","test")}
 zflat=z["test"].reshape(len(z["test"]),64,-1)
 rng=np.random.default_rng(shuffle_seed)
 perm=np.argsort(rng.random((len(zflat),64)),axis=1)
 shuffled=np.take_along_axis(zflat,perm[:,:,None],axis=1).reshape(z["test"].shape)
 sp=f(point_features(shuffled,neighbors)).reshape(y["test"].shape)
 error={s:np.sum((pred[s]-y[s])**2,axis=(1,2)) for s in pred}
 denom={s:np.sum(y[s]**2,axis=(1,2)) for s in pred}
 shuffle_error=np.sum((sp-y["test"])**2,axis=(1,2))
 return error,denom,shuffle_error,alpha
def r2_errors(y,p,training_y):
 scale=training_y.std(0).clip(1e-5);mean=training_y.mean(0)
 return ((p-y)/scale)**2,((y-mean)/scale)**2
def agg_ci(values,den,ix,draws):
 nums=np.stack([np.bincount(ix,weights=values[:,i],minlength=draws.shape[1]) for i in range(values.shape[1])],axis=1)
 dens=np.stack([np.bincount(ix,weights=den[:,i],minlength=draws.shape[1]) for i in range(den.shape[1])],axis=1)
 return (draws@nums)/np.maximum(draws@dens,1e-12)
def nuisance(rows,target,videos):
 output={}
 for s in SPLITS:
  rr=rows[s];label=np.array([r["label"] for r in rr]);vid=np.array([videos.index(r["video"]) for r in rr])
  w=np.array([r["x2"]-r["x1"] for r in rr]);h=np.array([r["y2"]-r["y1"] for r in rr])
  output[s]=np.column_stack((np.eye(3)[label],np.eye(len(videos))[vid],np.log(w.clip(1)),np.log(h.clip(1)),target[s]["brightness"]))
 return output
def cka(x,y):
 x=x-x.mean(0);y=y-y.mean(0)
 return float(np.sum((x.T@y)**2)/max(np.sqrt(np.sum((x.T@x)**2)*np.sum((y.T@y)**2)),1e-12))
def self_test():
 rng=np.random.default_rng(42);x=rng.normal(size=(500,8));y=x@rng.normal(size=(8,4))
 f,_=fit_multi(x[:300],y[:300],x[300:400],y[300:400])
 assert np.mean((f(x[400:])-y[400:])**2)<.001
 labels=(x[:,0]+x[:,1]>0).astype(int);p=fit_binary(x[:300],labels[:300],.001)
 assert ba(labels[400:],(p(x[400:])>=0).astype(int))>.9
 reduced=pca_fit(x[:300],4)(x);assert reduced.shape==(500,4) and np.isfinite(reduced).all()
 z=rng.normal(size=(20,8,8,4));t=z[...,0];perm=np.argsort(rng.random((20,64)),axis=1)
 shuffled=np.take_along_axis(z.reshape(20,64,4),perm[:,:,None],axis=1).reshape(z.shape)
 assert np.mean((shuffled[...,0]-t)**2)>1
 log("SELF_TEST_OK: ridge, class, PCA dimensions, spatial permutation")
def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument("folder",nargs="?");parser.add_argument("--self-test",action="store_true")
 parser.add_argument("--groups",nargs="+");parser.add_argument("--dims",nargs="+",type=int,default=[8,16])
 parser.add_argument("--neighbor-control",action="store_true")
 args=parser.parse_args();self_test()
 if args.self_test and not args.folder:return
 folder=Path(args.folder).resolve();manifest=json.loads((folder/"manifest.json").read_text())
 groups=args.groups or manifest["groups"]
 output=folder/"analysis";output.mkdir(exist_ok=True)
 fullrows={s:read_rows(folder/f"{s}_regions.csv") for s in SPLITS}
 masks={s:np.array([r["sample"] for r in rr]) for s,rr in fullrows.items()}
 rows={s:[r for r in rr if r["sample"]] for s,rr in fullrows.items()}
 targets={}
 for s in SPLITS:
  raw=np.load(folder/f"{s}_image_targets.npz");targets[s]={k:raw[k][masks[s]] for k in raw.files}
 labels={s:np.array([r["label"] for r in rr]) for s,rr in rows.items()}
 videos=sorted({r["video"] for r in rows["train"]})
 if any(r["video"] not in videos for r in rows["test"]):raise RuntimeError("Nuisance encoding unseen video")
 ix=np.array([videos.index(r["video"]) for r in rows["test"]])
 draws=np.random.default_rng(101).multinomial(len(videos),np.ones(len(videos))/len(videos),size=BOOT)
 context=nuisance(rows,targets,videos)
 desc_y={s:targets[s]["descriptors"] for s in SPLITS}
 base_f,_=fit_multi(context["train"],desc_y["train"],context["val"],desc_y["val"])
 base_p=base_f(context["test"])
 base_error,desc_den=r2_errors(desc_y["test"],base_p,desc_y["train"])
 class_rows=[];spatial_rows=[];descriptor_rows=[];pair_rows=[];cka_rows=[];strat_rows=[];predictions={}
 for model in groups:
  log("ANALYZE "+model)
  means={};spatial={};residuals={}
  for layer in LEVELS:
   rawmean={s:np.load(folder/model/s/f"{layer}.mean.npy")[masks[s]] for s in SPLITS}
   transform=pca_fit(rawmean["train"],16);means[layer]={s:transform(a) for s,a in rawmean.items()}
   maps={s:np.load(folder/model/s/f"{layer}.spatial.npy",mmap_mode="r")[masks[s]].transpose(0,2,3,1) for s in SPLITS}
   for s,a in maps.items():maps[s]=a-a.mean((1,2),keepdims=True)
   transform=pca_fit(maps["train"].reshape(-1,maps["train"].shape[-1]),16)
   spatial[layer]={s:transform(a).astype(np.float32) for s,a in maps.items()}
   # Pixel centering and shuffle do not change each ROI/channel distribution.
   if max(float(np.abs(z.mean((1,2))).max()) for z in spatial[layer].values())>1e-3:raise RuntimeError("Spatial centering failed")
   nf,_=fit_multi(context["train"],means[layer]["train"],context["val"],means[layer]["val"])
   residuals[layer]=means[layer]["test"]-nf(context["test"])
   del maps,rawmean
  for dim in args.dims:
   classes={};details={};desc_cache={}
   for layer in LEVELS:
    x={s:a[:,:dim] for s,a in means[layer].items()}
    classes[layer]={}
    for task in TASKS:
     metric,pred,keep,y=classifier(x,labels,task)
     boot,valid=class_boot(y,pred[keep],ix[keep],draws);lo,hi=interval(100*boot)
     class_rows.append(dict(model=model,layer=layer,dimensions=dim,task=task,BA=100*metric["ba"],AUC=metric["auc"],VAL_BA=100*metric["val_ba"],alpha=metric["alpha"],video_CI_low=lo,video_CI_high=hi,n=len(y)))
     classes[layer][task]=(metric,pred,keep,y,boot,valid)
     if dim==16:
      predictions[model+"__"+layer+"__"+task]=pred
      testrows=rows["test"];short=np.array([r["short_edge"] for r in testrows])
      for stratum,subset in [("short_lt16",short<16),("short_ge16",short>=16)]+[(v,ix==i) for i,v in enumerate(videos)]:
       k=keep&subset;yy=(labels["test"][k]==TASKS[task][1]).astype(int)
       if len(np.unique(yy))==2:strat_rows.append(dict(model=model,layer=layer,task=task,stratum=stratum,n=len(yy),BA=100*ba(yy,pred[k])))
    xx={s:np.column_stack((context[s],x[s])) for s in SPLITS}
    df,alphas=fit_multi(xx["train"],desc_y["train"],xx["val"],desc_y["val"])
    de,dd=r2_errors(desc_y["test"],df(xx["test"]),desc_y["train"]);desc_cache[layer]=(de,dd)
    for task,sl in DESC.items():
     err=de[:,sl].sum(1,keepdims=True);den=dd[:,sl].sum(1,keepdims=True)
     gain=(base_error[:,sl]-de[:,sl]).sum(1,keepdims=True)
     lo,hi=interval(agg_ci(gain,den,ix,draws)[:,0])
     descriptor_rows.append(dict(model=model,layer=layer,dimensions=dim,task=task,R2=1-float(err.sum()/den.sum()),nuisance_R2=1-float(base_error[:,sl].sum()/den.sum()),extra_R2=float(gain.sum()/den.sum()),video_CI_low=lo,video_CI_high=hi))
    z={s:a[...,:dim] for s,a in spatial[layer].items()}
    for neighbors in ([False,True] if args.neighbor_control and dim==16 else [False]):
     err,den,shuf,alphas=reconstruction(z,targets,neighbors=neighbors)
     if not neighbors:details[layer]=(err,den)
     boot=1-agg_ci(err["test"],den["test"],ix,draws)
     gain=agg_ci(shuf-err["test"],den["test"],ix,draws)
     for j,band in enumerate(BANDS):
      lo,hi=interval(boot[:,j]);gl,gh=interval(gain[:,j])
      spatial_rows.append(dict(model=model,layer=layer,dimensions=dim,context="neighbor3x3" if neighbors else "point",task=band,R2=1-float(err["test"][:,j].sum()/den["test"][:,j].sum()),VAL_R2=1-float(err["val"][:,j].sum()/den["val"][:,j].sum()),shuffled_R2=1-float(shuf[:,j].sum()/den["test"][:,j].sum()),video_CI_low=lo,video_CI_high=hi,shuffle_gain_low=gl,shuffle_gain_high=gh,alpha=alphas[j]))
    log(f"{model}/dim{dim}/{layer} singles complete")
   for rgb in [f"RGB_P{i}" for i in range(2,6)]:
    for ir in [f"IR_P{i}" for i in range(1,6)]:
     joint={s:np.column_stack((means[rgb][s][:,:dim],means[ir][s][:,:dim])) for s in SPLITS}
     transform=pca_fit(joint["train"],dim);joint={s:transform(a) for s,a in joint.items()}
     if dim==16:
      cka_rows.append(dict(model=model,rgb=rgb,ir=ir,raw_PCA16_CKA=cka(means[rgb]["test"],means[ir]["test"]),nuisance_residual_CKA=cka(residuals[rgb],residuals[ir])))
     for task in TASKS:
      metric,pred,keep,y=classifier(joint,labels,task)
      bm,valid=class_boot(y,pred[keep],ix[keep],draws)
      ar=classes[rgb][task];ai=classes[ir][task]
      if not (np.array_equal(valid,ar[5]) and np.array_equal(valid,ai[5])):raise RuntimeError("Bootstrap masks changed")
      low,high=interval(100*(bm-np.maximum(ar[4],ai[4])))
      pair_rows.append(dict(model=model,rgb=rgb,ir=ir,dimensions=dim,family="category",task=task,RGB=100*ar[0]["ba"],IR=100*ai[0]["ba"],JOINT=100*metric["ba"],gain=100*(metric["ba"]-max(ar[0]["ba"],ai[0]["ba"])),VAL_JOINT=100*metric["val_ba"],VAL_gain=100*(metric["val_ba"]-max(ar[0]["val_ba"],ai[0]["val_ba"])),video_CI_low=low,video_CI_high=high))
     xx={s:np.column_stack((context[s],joint[s])) for s in SPLITS}
     f,_=fit_multi(xx["train"],desc_y["train"],xx["val"],desc_y["val"])
     de,dd=r2_errors(desc_y["test"],f(xx["test"]),desc_y["train"])
     for task,sl in DESC.items():
      er=desc_cache[rgb][0][:,sl].sum(1,keepdims=True);ei=desc_cache[ir][0][:,sl].sum(1,keepdims=True)
      ej=de[:,sl].sum(1,keepdims=True);den=dd[:,sl].sum(1,keepdims=True)
      nums=np.stack([np.bincount(ix,weights=v[:,0],minlength=len(videos)) for v in (er,ei,ej)],axis=1)
      dens=np.bincount(ix,weights=den[:,0],minlength=len(videos));boot=draws@nums;dn=draws@dens
      lo,hi=interval((np.minimum(boot[:,0],boot[:,1])-boot[:,2])/np.maximum(dn,1e-12))
      solo=[1-float(v.sum()/den.sum()) for v in (er,ei)];jscore=1-float(ej.sum()/den.sum())
      pair_rows.append(dict(model=model,rgb=rgb,ir=ir,dimensions=dim,family="local_statistics",task=task,RGB=solo[0],IR=solo[1],JOINT=jscore,gain=jscore-max(solo),VAL_JOINT="",VAL_gain="",video_CI_low=lo,video_CI_high=hi))
     joined={s:np.concatenate((spatial[rgb][s][...,:dim],spatial[ir][s][...,:dim]),axis=-1) for s in SPLITS}
     transform=pca_fit(joined["train"].reshape(-1,2*dim),dim);joined={s:transform(a) for s,a in joined.items()}
     err,den,_,_=reconstruction(joined,targets)
     er,ei=details[rgb][0],details[ir][0]
     boot_r=agg_ci(er["test"],den["test"],ix,draws);boot_i=agg_ci(ei["test"],den["test"],ix,draws);boot_j=agg_ci(err["test"],den["test"],ix,draws)
     for j,band in enumerate(BANDS):
      solo=[1-float(v["test"][:,j].sum()/den["test"][:,j].sum()) for v in (er,ei)]
      val_solo=[1-float(v["val"][:,j].sum()/den["val"][:,j].sum()) for v in (er,ei)]
      jscore=1-float(err["test"][:,j].sum()/den["test"][:,j].sum());vscore=1-float(err["val"][:,j].sum()/den["val"][:,j].sum())
      lo,hi=interval(np.minimum(boot_r[:,j],boot_i[:,j])-boot_j[:,j])
      pair_rows.append(dict(model=model,rgb=rgb,ir=ir,dimensions=dim,family="spatial",task=band,RGB=solo[0],IR=solo[1],JOINT=jscore,gain=jscore-max(solo),VAL_JOINT=vscore,VAL_gain=vscore-max(val_solo),video_CI_low=lo,video_CI_high=hi))
     log(f"{model}/dim{dim}/{rgb}+{ir} pair complete")
   for name,values in [("class_profiles.csv",class_rows),("spatial_profiles.csv",spatial_rows),("local_statistics_profiles.csv",descriptor_rows),("pair_metrics.csv",pair_rows),("pair_similarity.csv",cka_rows),("class_stratified.csv",strat_rows)]:csvout(output/name,values)
  np.savez_compressed(output/f"{model}_class_predictions.npz",**{k:v for k,v in predictions.items() if k.startswith(model+"__")})
 selected=[]
 for model in groups:
  for family,tasks in (("category",TASKS),("spatial",BANDS)):
   for task in tasks:
    candidates=[r for r in pair_rows if r["model"]==model and r["dimensions"]==16 and r["family"]==family and r["task"]==task]
    if candidates:selected.append(max(candidates,key=lambda r:r["VAL_JOINT"]))
 csvout(output/"VAL_selected_pairs.csv",selected)
 summary=dict(source=str(folder),smoke_test=manifest["smoke_test"],groups=groups,dimensions=args.dims,neighbor_control=args.neighbor_control,
 rows={s:len(rr) for s,rr in rows.items()},counts={s:dict(zip(*[v.tolist() for v in np.unique(labels[s],return_counts=True)])) for s in SPLITS},
 class_rows=len(class_rows),spatial_rows=len(spatial_rows),descriptor_rows=len(descriptor_rows),pair_rows=len(pair_rows),
 analysis_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 methods="TRAIN-only z-score/PCA. Fixed 8/16 dimensions. Ridge penalties .001/.01/.1/1 picked on VAL. Native RF coordinates. Spatial ROI zero-mean per channel, reconstruct input fine/coarse Gaussian bands. Test cell shuffle preserves each channel distribution. Local-statistic decoder controls GT category, video, log width/height and image mean brightness. Joint PCA matches solo readout dimensions. CKA is auxiliary.",
 limits=["Given-GT-region probes do not evaluate image search or detector AP.","Class readability is not total or dominant semantics. Gradient/band statistics are not pure texture or shape.","Readability reflects these linear probes and PCA; low/negative R2 does not prove information absent.","Bootstrap resamples 8 TEST videos, not training seeds; TEST already used for exploratory analysis.","Native layers within one model are primary; comparison of A and P2P4 also includes independent training.","No detection-best pair or universal fusion rule inferred from CKA or probe ranking."])
 save_json(output/"summary.json",summary);log("Completed: "+str(output/"summary.json"))
if __name__=="__main__":main()

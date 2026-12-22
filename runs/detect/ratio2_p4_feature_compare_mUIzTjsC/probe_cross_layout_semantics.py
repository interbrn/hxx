"""Probe class readability in archived 2:1 layouts on shared labeled regions."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory, mkdtemp

from compare_a_person_p2 import read_csv
from evaluate_ab_cocoeval import write_json
import evaluate_cross_layouts as archive_io
from evaluate_multi_cross_layouts import MISSING, loader_for
from probe_fixed_r1_person_features import write_csv
from trace_ab import BASE, IMAGE_SIZE
from tools.ratio2_complement_runtime import configure_cuda_visibility, check_cuda_visibility

GROUPS=("A","A_P2cross","B","P2P4_cross","P2P5_cross","K_P2cross","J_P2cross")
STAGES=("p2","p3","p4","p5")
TASKS={"fire_background":(0,2),"person_background":(1,2),"fire_person":(0,1)}
SUMMARIES=BASE/"cross_layout_all16_C3dLU5"
COUNTS={"train":(250,65),"val":(105,26),"test":(195,50)}


def stable_rank(key):
    return hashlib.sha256(key.encode()).digest()


def test_focus():
    low = {(r["rgb"], int(r["target_index"])) for r in
           read_csv(SUMMARIES/"low_score_33_all_layouts.csv")}
    fire = {(r["rgb"], int(r["target_index"])) for r in
            read_csv(BASE/"cross_layout_coco_l6puv3dr/per_target_layouts.csv")
            if r["layout"]=="A_P2cross" and r["class"]=="fire" and r["R1_hit"]=="True" and r["A_hit"]=="False"}
    if (len(low),len(fire)) != (33,69):
        raise RuntimeError("Unable to reproduce existing target cohorts")
    return low,fire


def split_samples(data, output, check):
    from tools.run_ratio2_extensions import sha256

    ref = archive_io.read_json(archive_io.REFERENCE/"manifest.json")
    test = ref["splits"]["official_test"]
    if sha256(test["path"]) != test["sha256"]:
        raise RuntimeError("Official TEST list has changed")
    files = {"train":Path(data["train"]), "val":Path(data["val"]), "test":Path(test["path"])}
    key_sets = {name:set(path.read_text(encoding="utf-8").splitlines()) for name,path in files.items()}
    for left,right in (("train","val"),("train","test"),("val","test")):
        if key_sets[left] & key_sets[right]:
            raise RuntimeError("Shared frame across data lists")
    data_path=Path(data["path"])
    root=(data_path/data["rgb_dir"]).resolve()
    labels_root=(data_path/data["label_dir"]).resolve()
    low,fire=test_focus()
    target_frames={Path(frame).relative_to(root).with_suffix("").as_posix() for frame,_ in low|fire}
    selections={}
    for split,path in files.items():
        quota,bg_quota = (4,2) if check else COUNTS[split]
        bins=defaultdict(list)
        for key in key_sets[split]:
            if not key:
                continue
            label_file=labels_root/(key+".txt")
            labels={int(line.split()[0]) for line in label_file.read_text().splitlines() if line.strip()} if label_file.exists() else set()
            for c in labels or {2}:
                bins[c].append(key)
        common=set()
        for c in (0,1,2):
            if not bins[c]:
                raise RuntimeError(f"No class {c} in {split}")
            common.update(sorted(bins[c],key=lambda key:stable_rank(f"common-roi/{split}/{c}/{key}"))[:quota if c<2 else bg_quota])
        focus=target_frames if split=="test" and not check else set()
        rows=[key for key in path.read_text(encoding="utf-8").splitlines() if key in common|focus]
        out=output/f"{split}_frames.txt"
        out.write_text("\n".join(rows)+"\n",encoding="utf-8")
        general={str(root/(key+data["image_ext"])) for key in common}
        selections[split]=(out,general,len(rows))
    return selections,low,fire,{name:sha256(path) for name,path in files.items()}


def background_regions(boxes, image):
    """Deterministic matched-size nearby background windows, disjoint from all annotations."""
    import numpy as np
    rng=np.random.default_rng(int.from_bytes(stable_rank(image)[:8],"little"))
    bases=boxes if len(boxes) else [[265.,185.,285.,205.],[360.,270.,382.,298.]]
    selected=[]
    for x1,y1,x2,y2 in bases:
        w,h=min(x2-x1,80.),min(y2-y1,80.)
        if min(w,h)<=0:
            continue
        cx,cy=(x1+x2)/2,(y1+y2)/2
        for attempt in range(60):
            radius=rng.uniform(1.4,3.2) if attempt<40 else rng.uniform(3.2,6.)
            angle=rng.uniform(0,6.2831853)
            x=float(np.clip(cx+np.cos(angle)*max(w,10.)*radius-w*.5,0,640.-w))
            y=float(np.clip(cy+np.sin(angle)*max(h,10.)*radius-h*.5,0,480.-h))
            proposed=[x,y,x+w,y+h]
            if any(min(proposed[2],b[2])>max(proposed[0],b[0]) and min(proposed[3],b[3])>max(proposed[1],b[1])
                   for b in [*boxes,*selected]):
                continue
            selected.append(proposed)
            break
    return selected


def rows_and_grid(validator,batch,general,low,fire):
    import torch

    records, grids=[],[]
    frac=torch.tensor([1/6,1/2,5/6],device=batch["img"].device)
    for index,path in enumerate(batch["im_file"]):
        frame=str(Path(path).resolve())
        prepared=validator._prepare_batch(index,batch)
        if tuple(prepared["imgsz"])!=IMAGE_SIZE or tuple(prepared["ori_shape"])!=IMAGE_SIZE:
            raise RuntimeError("Unexpected RGB geometry")
        gt=prepared["bbox"].tolist()
        identities=prepared["cls"].tolist()
        boxes=gt+background_regions(gt,frame)
        if not boxes:
            raise RuntimeError("Missing regions")
        for i,box in enumerate(boxes):
            records.append({"rgb":frame,"target_index":i if i<len(gt) else -1,
                            "label":int(identities[i]) if i<len(gt) else 2,
                            "video":Path(frame).stem.split("_frame_")[0],
                            "short_edge":min(box[2]-box[0],box[3]-box[1]),
                            "sample":frame in general,"low_33":i<len(gt) and (frame,i) in low,
                            "lost_fire_69":i<len(gt) and (frame,i) in fire,
                            "x1":box[0],"y1":box[1],"x2":box[2],"y2":box[3]})
        box=torch.tensor(boxes,device=batch["img"].device,dtype=torch.float32)
        xs=(box[:,0,None]+(box[:,2]-box[:,0])[:,None]*frac)*2/640-1
        ys=(box[:,1,None]+(box[:,3]-box[:,1])[:,None]*frac)*2/480-1
        grids.append(torch.stack((xs[:,None,:].expand(-1,3,-1),ys[:,:,None].expand(-1,-1,3)),dim=-1).reshape(-1,9,2))
    grid=grids[0].new_zeros((len(grids),max(len(z) for z in grids),9,2))
    for i,values in enumerate(grids):
        grid[i,:len(values)]=values
    return records, grid, [len(z) for z in grids]


def extract(archive,model,batch_size,device,output,selections,low,fire):
    import numpy as np
    import torch
    import torch.nn.functional as F

    features,rows={},{}
    captured={}
    with ExitStack() as stack, torch.inference_mode():
        for stage in STAGES:
            module=model.fusion_convs[stage]
            def save_input(_module,inputs,stage=stage):
                captured["IR_"+stage.upper()]=inputs[1].detach()
            def save_output(_module,_inputs,value,stage=stage):
                captured["FUSED_"+stage.upper()]=value.detach()
            stack.enter_context(module.register_forward_pre_hook(save_input))
            stack.enter_context(module.register_forward_hook(save_output))
        for split,(path,general,count) in selections.items():
            validator,loader=loader_for(path,archive.data,output,batch_size,device)
            rows[split]=[]
            by_layer=defaultdict(list)
            seen=0
            for batch in loader:
                batch=validator.preprocess(batch)
                regions,grid,lengths=rows_and_grid(validator,batch,general,low,fire)
                captured.clear()
                model(batch["img"])
                if len(captured)!=8:
                    raise RuntimeError("Missing fusion features")
                rows[split].extend(regions)
                for layer,feat in captured.items():
                    sampled=F.grid_sample(feat.float(),grid,padding_mode="border",align_corners=False).mean(-1)
                    by_layer[layer].append(np.concatenate(
                        [sampled[i,:,:n].T.cpu().numpy() for i,n in enumerate(lengths)],axis=0))
                seen+=len(lengths)
            if seen!=count:
                raise RuntimeError(f"{split} lost images: {seen}/{count}")
            features[split]={layer:np.concatenate(values) for layer,values in by_layer.items()}
            print(f"{split}: {seen} frames, {len(rows[split])} regions",flush=True)
    return rows,features


def fit(features,labels,alpha):
    import numpy as np
    from scipy.linalg import solve

    weights=1/np.bincount(labels,minlength=2)[labels]
    weights/=weights.sum()
    mean=weights@features
    scale=np.sqrt(weights@((features-mean)**2)).clip(1e-5)
    matrix=np.column_stack(((features-mean)/scale,np.ones(len(features))))
    penalty=np.eye(matrix.shape[1])*alpha
    penalty[-1,-1]=0.
    vector=solve(matrix.T@(matrix*weights[:,None])+penalty,matrix.T@((labels*2-1)*weights),assume_a="pos")
    return lambda x: (x-mean)/scale@vector[:-1]+vector[-1]


def evaluate(rows,features):
    import numpy as np
    from scipy.stats import rankdata

    truth={split:np.array([r["label"] for r in values]) for split,values in rows.items()}
    sample={split:np.array([r["sample"] for r in values]) for split,values in rows.items()}
    metrics, predictions={},{}
    for layer in features["test"]:
        metrics[layer],predictions[layer]={},{}
        for task,(left,right) in TASKS.items():
            parts={}
            for split in ("train","val","test"):
                keep=np.isin(truth[split],[left,right]) & sample[split]
                parts[split]=(features[split][layer][keep],(truth[split][keep]==right).astype(int),keep)
            if any(len(set(y))!=2 for _,y,_ in parts.values()):
                raise RuntimeError(f"{layer}/{task} requires both labels in each split")
            val,val_y,_=parts["val"]
            candidates=[]
            for alpha in (.001,.01,.1,1.):
                probe=fit(*parts["train"][:2],alpha)
                hit=(probe(val)>=0)==val_y
                acc=(hit[val_y==0].mean()+hit[val_y==1].mean())/2
                candidates.append((float(acc),alpha,probe))
            val_acc,alpha,probe=max(candidates,key=lambda row:row[0])
            margins=probe(features["test"][layer])
            _,test_y,mask=parts["test"]
            scores=margins[mask]
            ok=(scores>=0)==test_y
            c0,c1=(int((test_y==i).sum()) for i in (0,1))
            auc=(rankdata(scores)[test_y==1].sum()-c1*(c1+1)/2)/(c0*c1)
            metrics[layer][task]={"balanced_accuracy":float((ok[test_y==0].mean()+ok[test_y==1].mean())/2),
                                 "auc":float(auc),"left_recall":float(ok[test_y==0].mean()),
                                 "right_recall":float(ok[test_y==1].mean()),"counts":[c0,c1],
                                 "val_accuracy":val_acc,"alpha":alpha}
            predictions[layer][task]=(margins>=0).astype(int)
    return metrics,predictions


def run(output,uuid,check,groups):
    import numpy as np
    import torch
    from tools.run_ratio2_extensions import sha256

    torch.set_num_threads(2)
    if uuid:
        check_cuda_visibility(uuid,torch.cuda.device_count())
    device=torch.device("cuda:0" if uuid else "cpu")
    archive_io.LAYOUTS.update(MISSING)
    archives=archive_io.detector_archives()
    batches=4 if check else 8
    selections,low,fire,hashes=split_samples(archives["A"].data,output,check)
    write_json(output/"manifest.json",{"splits":hashes,"device":str(device),"gpu_uuid":uuid,"groups":groups,
              "region":"same RGB-coordinate 3x3 within-ROI samples averaged; size-matched disjoint nearby background windows",
              "train_val_test_selected_frames":{name:count for name,(_,_,count) in selections.items()},
              "sample_lists_sha256":{name:sha256(path) for name,(path,_,_) in selections.items()},
              "weights":{name:archives[name].manifest() for name in groups},"batch":batches,"smoke_test":check})
    canonical=None
    summary={}
    for name in groups:
        model=archives[name].model(device).eval()
        if name in archive_io.LAYOUTS:
            archive_io.verify_routing(name,model)
        print(f"GROUP {name}",flush=True)
        rows,features=extract(archives[name],model,batches,device,output,selections,low,fire)
        if canonical is None:
            canonical=rows
            for split,items in rows.items(): write_csv(output/f"{split}_regions.csv",items)
        if rows!=canonical:
            raise RuntimeError(f"{name} changed probe regions or annotation order")
        metrics,preds=evaluate(rows,features)
        np.savez_compressed(output/f"{name}_probe_predictions.npz",
                            **{f"{layer}__{task}":v for layer,d in preds.items() for task,v in d.items()})
        summary[name]=metrics
        write_json(output/f"{name}_semantic.json",metrics)
        print(f"COMPLETE {name}",flush=True)
        del model
    write_json(output/"semantic_summary.json", summary)
    print(f"Semantic probe complete: {output}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--gpu",type=int,choices=range(4))
    parser.add_argument("--allow-shared-gpu",action="store_true")
    parser.add_argument("--groups",nargs="+",choices=GROUPS,default=list(GROUPS))
    args=parser.parse_args()
    uuid=subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=uuid","--format=csv,noheader"],
        text=True).strip() if args.gpu is not None else None
    configure_cuda_visibility(uuid,args.allow_shared_gpu,cpu=uuid is None)
    if args.check:
        with TemporaryDirectory(prefix="cross_semantic_check_") as folder:
            run(Path(folder),uuid,True,args.groups)
    else:
        path=Path(mkdtemp(prefix="cross_semantic_",dir=BASE))
        print(f"Output: {path}",flush=True)
        run(path,uuid,False,args.groups)

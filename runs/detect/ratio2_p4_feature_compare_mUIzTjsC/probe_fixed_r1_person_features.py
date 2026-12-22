"""Probe personnel scores and spatial/category features under fixed R1 IR degradation."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
import subprocess

from probe_p3_ir_detail import validation_subset
from trace_ab import BASE, IMAGE_SIZE, associate, load_archives, trace_boxes
from trace_resolution_chain_test import REFERENCE, R1
from tools.ratio2_complement_runtime import check_cuda_visibility, configure_cuda_visibility

LAYERS = ("IR_P1","IR_P2","IR_P3","IR_P4","IR_P5","FUSED_P2","FUSED_P3","FUSED_P4","FUSED_P5")
CONDITIONS = ("native","reduced")
CHAIN = BASE / "resolution_chain_test_6xgr2gkz"


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")


def write_csv(path,rows):
    if not rows:
        return
    with path.open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def balanced_accuracy(labels,scores):
    import numpy as np
    predictions=scores.argmax(axis=1)
    recalls=[float((predictions[labels==label]==label).mean()) if (labels==label).any() else None for label in (0,1)]
    valid=[value for value in recalls if value is not None]
    return {"balanced_accuracy":sum(valid)/len(valid),"background_recall":recalls[0],"person_recall":recalls[1],
            "counts":[int((labels==label).sum()) for label in (0,1)]}


def fit_probe(train,labels,alpha):
    import numpy as np
    from scipy.linalg import solve

    counts=np.bincount(labels,minlength=2)
    if (counts==0).any():
        raise RuntimeError("Probe training requires personnel and background examples")
    weights=1/counts[labels]
    weights=weights/weights.sum()
    mean=(train*weights[:,None]).sum(axis=0)
    scale=np.sqrt(((train-mean)**2*weights[:,None]).sum(axis=0)).clip(1e-5)
    centered=(train-mean)/scale
    x=np.column_stack((centered,np.ones(len(centered))))
    y=np.eye(2)[labels]
    gram=x.T@(x*weights[:,None])
    penalty=np.eye(gram.shape[0])*alpha
    penalty[-1,-1]=0
    coef=solve(gram+penalty,x.T@(y*weights[:,None]),assume_a="pos")
    return mean,scale,coef


def predict_probe(probe,features):
    import numpy as np
    mean,scale,coef=probe
    return np.column_stack(((features-mean)/scale,np.ones(len(features))))@coef


def fit_and_evaluate(output,embeddings):
    from statistics import mean

    report={}
    for layer in LAYERS:
        report[layer]={}
        for condition in CONDITIONS:
            training=embeddings["train"][condition][layer]
            labels=embeddings["train"]["labels"]
            validation=embeddings["val"][condition][layer]
            validation_labels=embeddings["val"]["labels"]
            choices=[]
            for alpha in (.001,.01,.1,1.0):
                probe=fit_probe(training,labels,alpha)
                metric=balanced_accuracy(validation_labels,predict_probe(probe,validation))
                choices.append((metric["balanced_accuracy"],alpha,probe))
            best,alpha,probe=max(choices,key=lambda item:item[0])
            result={"selected_alpha":alpha,"validation_balanced_accuracy":best}
            for evaluation_condition in CONDITIONS:
                test=embeddings["test"][evaluation_condition][layer]
                scores=predict_probe(probe,test)
                metric=balanced_accuracy(embeddings["test"]["labels"],scores)
                metric["person_recall_by_resolution_cohort"]={}
                for cohort in ("both_hit","both_miss","resolution_lost","resolution_gained"):
                    selected=embeddings["test"]["cohorts"]==cohort
                    if selected.any():
                        metric["person_recall_by_resolution_cohort"][cohort]={
                            "targets":int(selected.sum()),
                            "person_recall":float((scores[selected].argmax(axis=1)==1).mean()),
                        }
                result["test_"+evaluation_condition]=metric
            report[layer][condition+"_trained_probe"]=result
    write_json(output/"category_probe.json",report)
    print("Category probes completed: TRAIN fit, VAL selection, TEST evaluation.",flush=True)
    return report


def background_boxes(truth,image_seed):
    import numpy as np
    from ultralytics.utils.metrics import box_iou
    import torch

    rng=np.random.default_rng(image_seed)
    people=[box for box,label in truth if label==1]
    sizes=[(box[2]-box[0],box[3]-box[1]) for box in people] or [(16.,40.)]
    blocked=torch.tensor([box for box,_ in truth],dtype=torch.float32).reshape(-1,4)
    result=[]
    for width,height in sizes:
        if width>=640 or height>=480:
            continue
        left=rng.uniform(0,640-width,48)
        top=rng.uniform(0,480-height,48)
        candidates=torch.tensor(np.column_stack((left,top,left+width,top+height)),dtype=torch.float32)
        if len(blocked):
            valid=box_iou(candidates,blocked).amax(dim=1)<.01
        else:
            valid=torch.ones(len(candidates),dtype=torch.bool)
        index=valid.nonzero(as_tuple=True)[0]
        if len(index):
            result.append(candidates[int(index[0])].tolist())
    return result


def region_weights(boxes,height,width,device):
    import torch

    bounds=torch.tensor(boxes,device=device,dtype=torch.float32)
    x1,y1,x2,y2=bounds.unbind(dim=1)
    gx=torch.arange(width,device=device,dtype=torch.float32)
    gy=torch.arange(height,device=device,dtype=torch.float32)
    wx=(torch.minimum(gx[None]+1,x2[:,None]*width/640)-torch.maximum(gx[None],x1[:,None]*width/640)).clamp(0,1)
    wy=(torch.minimum(gy[None]+1,y2[:,None]*height/480)-torch.maximum(gy[None],y1[:,None]*height/480)).clamp(0,1)
    return wy[:,:,None]*wx[:,None,:]


def summarize_spatial(rows):
    from statistics import median

    report={}
    for layer in LAYERS:
        report[layer]={}
        groups=defaultdict(list)
        for row in rows:
            if row["layer"]==layer:
                groups["all_people"].append(row)
                groups[row["resolution_cohort"]].append(row)
        for cohort,group in groups.items():
            deltas=[row["reduced_target_background_contrast"]-row["native_target_background_contrast"]
                    for row in group if row["reduced_target_background_contrast"] is not None
                    and row["native_target_background_contrast"] is not None]
            radius=[row["reduced_normalized_response_radius"]-row["native_normalized_response_radius"]
                    for row in group if row["reduced_normalized_response_radius"] is not None
                    and row["native_normalized_response_radius"] is not None]
            report[layer][cohort]={
                "targets":len(group),"contrast_pairs":len(deltas),
                "median_contrast_change":median(deltas) if deltas else None,
                "contrast_decreased":sum(value<0 for value in deltas),
                "radius_pairs":len(radius),
                "median_normalized_response_radius_change":median(radius) if radius else None,
                "response_radius_increased":sum(value>0 for value in radius),
            }
    return report


def run(output,uuid,check):
    import numpy as np
    import torch
    from torch.nn import functional as F
    from ultralytics.nn.tasks import attempt_load_one_weight
    from ultralytics.utils.metrics import box_iou
    from tools.run_ratio2_extensions import sha256

    torch.set_num_threads(2)
    if uuid:
        check_cuda_visibility(uuid,torch.cuda.device_count())
    device=torch.device("cuda:0" if uuid else "cpu")
    archives=load_archives()
    reference=json.loads((REFERENCE/"manifest.json").read_text())
    chain=json.loads((CHAIN/"manifest.json").read_text())
    if sha256(R1)!=chain["R1_weights_sha256"]:
        raise RuntimeError("R1 checkpoint differs from audited resolution comparison")
    data={**archives["A"].data,"resolution_ratio":1,"ir_size":[480,640]}
    split_paths={
        "train":Path(data["train"]),"val":Path(data["val"]),
        "test":Path(reference["splits"]["official_test"]["path"]),
    }
    if sha256(split_paths["test"])!=chain["test_sha256"]:
        raise RuntimeError("TEST image list changed")
    with (CHAIN/"per_target_chain.csv").open(encoding="utf-8-sig",newline="") as file:
        cohorts={}
        for row in csv.DictReader(file):
            if row["class"]!="person":
                continue
            r1,a=row["R1_detected"]=="True",row["A_detected"]=="True"
            cohorts[(row["rgb"],int(row["target_index"]))]={
                (True,True):"both_hit",(False,False):"both_miss",(True,False):"resolution_lost",
                (False,True):"resolution_gained"}[r1,a]
    cutoff=json.loads((CHAIN/"chain_summary.json").read_text())["classes"]["person"]["working_points_all_sizes"]["R1"]["confidence"]
    model,_=attempt_load_one_weight(str(R1),device=device,fuse=True)
    model.eval()
    if model.fusion_type!="concat" or model.resolution_ratio!=1:
        raise RuntimeError("Expected the archived R1 same-layer model")
    captured={}
    hooks=ExitStack()
    def capture_input(stage):
        def save(_module,inputs):
            captured["RGB_"+stage.upper()],captured["IR_"+stage.upper()]=inputs
        return save
    def capture_output(name):
        def save(_module,_inputs,output):
            captured[name]=output
        return save
    hooks.enter_context(model.backbone_ir[model.IR_P1_LAYER].register_forward_hook(capture_output("IR_P1")))
    for stage in ("p2","p3","p4","p5"):
        layer=model.fusion_convs[stage]
        hooks.enter_context(layer.register_forward_pre_hook(capture_input(stage)))
        hooks.enter_context(layer.register_forward_hook(capture_output("FUSED_"+stage.upper())))

    embeddings={}
    scores_report=[]
    spatial=[]
    with hooks,torch.inference_mode():
        for split,path in split_paths.items():
            folder=output/split
            folder.mkdir()
            keys=[line.strip() for line in path.read_text().splitlines() if line.strip()]
            if check:
                selected=[]
                requested=set()
                for key in keys:
                    label_file=Path(data["path"])/data["label_dir"]/(key+".txt")
                    labels=label_file.read_text().splitlines() if label_file.exists() else []
                    kinds={int(line.split()[0]) for line in labels if line.strip()}
                    for category in ("person","empty"):
                        eligible=(1 in kinds) if category=="person" else not kinds
                        if eligible and category not in requested:
                            selected.append(key)
                            requested.add(category)
                    if len(requested)==2:
                        break
                path=folder/"check_images.txt"
                path.write_text("\n".join(selected)+"\n")
            view={**data,"val":str(path)}
            validator,loader=validation_subset(replace(archives["A"],data=view),None,device,folder)
            vectors={condition:{layer:[] for layer in LAYERS} for condition in CONDITIONS}
            labels_for_probe=[]
            cohorts_for_probe=[]
            region_metadata=[]
            expected={"train":3451,"val":633,"test":1739}
            person_count=0
            for step,batch in enumerate(loader,1):
                batch=validator.preprocess(batch)
                prepared=validator._prepare_batch(0,batch)
                if tuple(prepared["ori_shape"])!=IMAGE_SIZE or tuple(prepared["imgsz"])!=IMAGE_SIZE:
                    raise RuntimeError("Unexpected paired-input geometry")
                image=batch["im_file"][0]
                truth=prepared["bbox"].cpu()
                classes=prepared["cls"].cpu()
                indices=(classes==1).nonzero(as_tuple=True)[0].tolist()
                boxes=[truth[index].tolist() for index in indices]
                person_count+=len(indices)
                backgrounds=background_boxes([(box,int(label)) for box,label in zip(truth.tolist(),classes.tolist())],step)
                regions=boxes+backgrounds
                if not regions:
                    continue
                labels_for_probe.extend([1]*len(boxes)+[0]*len(backgrounds))
                region_cohorts=[cohorts[(image,index)] if split=="test" else "person" for index in indices]
                region_cohorts+=["background"]*len(backgrounds)
                cohorts_for_probe.extend(region_cohorts)
                for region_index,box in enumerate(regions):
                    region_metadata.append({
                        "rgb":image,"target_index":indices[region_index] if region_index<len(indices) else -1,
                        "class":"person" if region_index<len(indices) else "sampled_background",
                        "cohort":region_cohorts[region_index],
                        **dict(zip(("x1","y1","x2","y2"),box,strict=True)),
                    })
                native=batch["img"]
                reduced=native.clone()
                reduced[:,:3]=F.interpolate(F.avg_pool2d(native[:,:3],2,2),size=native.shape[-2:],mode="nearest")
                features={}
                observations={}
                for condition,inputs in (("native",native),("reduced",reduced)):
                    captured.clear()
                    observations[condition]=trace_boxes(model(inputs),prepared,validator,class_id=None)
                    features[condition]=dict(captured)
                    for layer in LAYERS:
                        fmap=captured[layer][0].float()
                        height,width=fmap.shape[-2:]
                        weights=region_weights(regions,height,width,device)
                        normalized=weights/weights.sum(dim=(1,2),keepdim=True).clamp_min(1e-8)
                        pooled=torch.einsum("nhw,chw->nc",normalized,fmap)
                        vectors[condition][layer].append(pooled.cpu().numpy())
                for stage in ("P2","P3","P4","P5"):
                    if not torch.equal(features["native"]["RGB_"+stage],features["reduced"]["RGB_"+stage]):
                        raise RuntimeError("RGB control features changed")

                if split=="test" and indices:
                    raw_iou={condition:box_iou(value[0],truth[indices])
                             for condition,value in observations.items()}
                    matched={}
                    for condition,value in observations.items():
                        matched[condition]={index for label,score,index,_ in associate(
                            value[2],truth,classes,range(len(truth)))
                            if label=="person" and index is not None and score>=cutoff}
                    for local,index in enumerate(indices):
                        original=raw_iou["native"][:,local]
                        eligible=original>=.5
                        anchor=int(observations["native"][1][1].masked_fill(~eligible,-1).argmax()
                                   if eligible.any() else original.argmax())
                        row={"rgb":image,"video":Path(image).stem.split("_frame_")[0],"target_index":index,
                             "resolution_cohort":cohorts[(image,index)],
                             "short_edge_px":min(boxes[local][2]-boxes[local][0],boxes[local][3]-boxes[local][1]),
                             "native_anchor_was_qualified":bool(eligible.any())}
                        for condition in CONDITIONS:
                            iou=raw_iou[condition][:,local]
                            row[condition+"_same_anchor_score"]=float(observations[condition][1][1,anchor])
                            row[condition+"_same_anchor_iou"]=float(iou[anchor])
                            row[condition+"_detected"]=index in matched[condition]
                        expected_detection=cohorts[(image,index)] in {"both_hit","resolution_lost"}
                        if row["native_detected"]!=expected_detection:
                            raise RuntimeError("Native R1 replay differs from the audited TEST result")
                        scores_report.append(row)
                    for layer in LAYERS:
                        height,width=features["native"][layer].shape[-2:]
                        fg=region_weights(boxes,height,width,device)
                        all_gt=region_weights(truth.tolist(),height,width,device)
                        blocked=all_gt.amax(dim=0)
                        context=[]
                        for x1,y1,x2,y2 in boxes:
                            padx,pady=max(8,(x2-x1)*.5),max(8,(y2-y1)*.5)
                            context.append([max(0,x1-padx),max(0,y1-pady),min(640,x2+padx),min(480,y2+pady)])
                        outer=region_weights(context,height,width,device)
                        bg=(outer-blocked).clamp_min(0)
                        centers=torch.tensor([[(box[0]+box[2])/2,(box[1]+box[3])/2] for box in boxes],device=device)
                        diagonal=torch.tensor([((box[2]-box[0])**2+(box[3]-box[1])**2)**.5 for box in boxes],device=device)
                        gy=(torch.arange(height,device=device,dtype=torch.float32)+.5)*480/height
                        gx=(torch.arange(width,device=device,dtype=torch.float32)+.5)*640/width
                        distance2=(gx[None,None,:]-centers[:,0,None,None])**2+(gy[None,:,None]-centers[:,1,None,None])**2
                        response={}
                        for condition in CONDITIONS:
                            rms=features[condition][layer][0].float().square().mean(dim=0).sqrt()
                            target=(rms*fg).sum(dim=(1,2))/fg.sum(dim=(1,2)).clamp_min(1e-8)
                            background=(rms*bg).sum(dim=(1,2))/bg.sum(dim=(1,2)).clamp_min(1e-8)
                            # Same model and layer across conditions; normalized target-vs-context response.
                            contrast=(target-background)/(target+background).clamp_min(1e-8)
                            excess=(rms[None]-background[:,None,None]).clamp_min(0)*outer
                            energy=excess.sum(dim=(1,2))
                            radius=((excess*distance2).sum(dim=(1,2))/energy.clamp_min(1e-8)).sqrt()/diagonal.clamp_min(1e-8)
                            response[condition]=(contrast.cpu().tolist(),bg.sum(dim=(1,2)).cpu().tolist(),
                                                 radius.cpu().tolist(),energy.cpu().tolist())
                        for local,index in enumerate(indices):
                            row={"rgb":image,"video":Path(image).stem.split("_frame_")[0],"target_index":index,
                                 "resolution_cohort":cohorts[(image,index)],"layer":layer}
                            for condition,(values,bg_area,radius,energy) in response.items():
                                row[condition+"_target_background_contrast"]=values[local] if bg_area[local]>0 else None
                                row[condition+"_normalized_response_radius"]=radius[local] if energy[local]>0 and bg_area[local]>0 else None
                            spatial.append(row)
                if step%250==0 or step==len(loader.dataset):
                    print(f"{split}: {step}/{len(loader.dataset)} pairs; original and reduced IR",flush=True)
            if not check and person_count!=expected[split]:
                raise RuntimeError(f"Unexpected personnel count in {split}: {person_count}")
            embeddings[split]={"labels":np.asarray(labels_for_probe,dtype=np.int64),
                               "cohorts":np.asarray(cohorts_for_probe)}
            write_csv(folder/"region_metadata.csv",region_metadata)
            for condition in CONDITIONS:
                embeddings[split][condition]={layer:np.concatenate(vectors[condition][layer],axis=0) for layer in LAYERS}
                np.savez_compressed(folder/(condition+"_person_background_features.npz"),
                                    labels=embeddings[split]["labels"],cohorts=embeddings[split]["cohorts"],
                                    **embeddings[split][condition])
    write_csv(output/"person_score_changes.csv",scores_report)
    write_csv(output/"person_spatial_changes.csv",spatial)
    probes=fit_and_evaluate(output,embeddings)
    from statistics import median
    cohorts_report={}
    for cohort in sorted({row["resolution_cohort"] for row in scores_report}):
        rows=[row for row in scores_report if row["resolution_cohort"]==cohort]
        cohorts_report[cohort]={
            "targets":len(rows),
            "native_detected":sum(row["native_detected"] for row in rows),
            "reduced_detected":sum(row["reduced_detected"] for row in rows),
            "median_same_anchor_score_change":median(row["reduced_same_anchor_score"]-row["native_same_anchor_score"] for row in rows),
            "median_same_anchor_iou_change":median(row["reduced_same_anchor_iou"]-row["native_same_anchor_iou"] for row in rows),
        }
    summary={"weights_sha256":sha256(R1),"gpu_uuid":uuid,"smoke_test":check,
             "intervention":"Fixed R1 network: IR float avgpool x2 then nearest resize back; RGB unchanged",
             "background_definition":"Deterministic annotation-excluding ROI samples with IoU < 0.01 to all GT boxes",
             "person_threshold":cutoff,"scores_by_resolution_cohort":cohorts_report,
             "spatial_features":summarize_spatial(spatial),"probe_layers":list(probes),
             "split_sha256":{name:sha256(path) for name,path in split_paths.items()}}
    write_json(output/"summary.json",summary)
    print(json.dumps(cohorts_report,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu",type=int,choices=range(4))
    parser.add_argument("--allow-shared-gpu",action="store_true")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    if args.allow_shared_gpu and args.gpu is None:
        parser.error("--allow-shared-gpu requires --gpu")
    if args.check and args.gpu is not None:
        parser.error("--check runs on CPU")
    uuid=subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=uuid","--format=csv,noheader"],
                                 text=True).strip() if args.gpu is not None else None
    configure_cuda_visibility(uuid,args.allow_shared_gpu,cpu=uuid is None)
    if args.check:
        with TemporaryDirectory(prefix="fixed_r1_person_check_") as temp:
            run(Path(temp),uuid,True)
        return
    output=Path(mkdtemp(prefix="fixed_r1_person_features_",dir=BASE))
    print(f"Output directory: {output}",flush=True)
    run(output,uuid,False)
    print(f"Completed: {output/'summary.json'}",flush=True)


if __name__=="__main__":
    main()

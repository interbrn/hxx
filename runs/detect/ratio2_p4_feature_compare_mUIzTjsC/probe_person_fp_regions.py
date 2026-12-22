"""Test IR P2-route contribution to audited low-overlap person candidates."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
import csv
import json
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory,mkdtemp

from probe_fixed_r1_person_features import region_weights,write_csv,write_json
from probe_p3_ir_detail import validation_subset
from trace_ab import BASE,IMAGE_SIZE,associate,load_archives,trace_boxes
from trace_resolution_chain_test import R1,REFERENCE
from tools.ratio2_complement_runtime import configure_cuda_visibility,check_cuda_visibility

REVIEW=BASE/"person_fp_review_kzpkjae1"


def boxes_tensor(boxes,device):
    import torch
    return torch.tensor(boxes,dtype=torch.float32,device=device).reshape(-1,4)


def overlap_score(raw,region):
    from ultralytics.utils.metrics import box_iou

    boxes,scores,after=raw
    iou=box_iou(boxes,boxes_tensor([region],"cpu")).flatten()
    qualified=iou>=.5
    score=float(scores[1,qualified].max()) if qualified.any() else None
    after=after[after[:,5]==1]
    overlap=box_iou(after[:,:4],boxes_tensor([region],"cpu")).flatten()
    selected=overlap>=.5
    post=float(after[selected,4].max()) if selected.any() else None
    return score,post


def feature_statistics(features,region):
    import torch
    results={}
    x1,y1,x2,y2=region
    padx,pady=max(12,(x2-x1)*.5),max(12,(y2-y1)*.5)
    outer=[max(0,x1-padx),max(0,y1-pady),min(640,x2+padx),min(480,y2+pady)]
    for name,feature in features.items():
        response=feature[0].float().square().mean(dim=0).sqrt()
        height,width=response.shape
        fg=region_weights([region],height,width,response.device)[0]
        surrounding=(region_weights([outer],height,width,response.device)[0]-fg).clamp_min(0)
        mean=(response*fg).sum()/fg.sum().clamp_min(1e-8)
        background=(response*surrounding).sum()/surrounding.sum().clamp_min(1e-8)
        contrast=(mean-background)/(mean+background).clamp_min(1e-8)
        values=response[fg>0]
        ranks=torch.searchsorted(response.flatten().sort().values,values.contiguous()).float()/response.numel()
        percentile=(ranks*fg[fg>0]).sum()/fg.sum().clamp_min(1e-8)
        results[name]={"roi_rms":float(mean),"context_contrast":float(contrast),"within_image_percentile":float(percentile)}
    return results


def control_region(region,truth,all_candidates,ir_feature,seed):
    import numpy as np
    from ultralytics.utils.metrics import box_iou
    import torch

    x1,y1,x2,y2=region
    width,height=x2-x1,y2-y1
    if width>=640 or height>=480:
        return None,None
    rng=np.random.default_rng(seed)
    left=rng.uniform(0,640-width,96)
    top=rng.uniform(0,480-height,96)
    proposals=boxes_tensor(np.column_stack((left,top,left+width,top+height)),"cpu")
    blocked=boxes_tensor(truth+all_candidates,"cpu")
    keep=box_iou(proposals,blocked).amax(dim=1)<.01
    proposals=proposals[keep]
    if not len(proposals):
        return None,None
    rms=ir_feature[0].float().square().mean(dim=0).sqrt()
    h,w=rms.shape
    masks=region_weights(proposals.tolist(),h,w,rms.device)
    strengths=(masks*rms).sum(dim=(1,2))/masks.sum(dim=(1,2)).clamp_min(1e-8)
    mask=region_weights([region],h,w,rms.device)[0]
    original=(mask*rms).sum()/mask.sum().clamp_min(1e-8)
    similarity=(strengths.clamp_min(1e-8).log()-original.clamp_min(1e-8).log()).abs()
    selected=int(similarity.argmin())
    return proposals[selected].tolist(),float(strengths[selected]/original.clamp_min(1e-8))


def run(output,uuid,check,review):
    import torch
    from tools.run_ratio2_extensions import sha256
    from ultralytics.nn.tasks import attempt_load_one_weight
    from ultralytics.utils.metrics import box_iou

    torch.set_num_threads(2)
    if uuid:
        check_cuda_visibility(uuid,torch.cuda.device_count())
    device=torch.device("cuda:0" if uuid else "cpu")
    manifest=json.loads((review/"manifest.json").read_text())
    cases=manifest["candidates"]
    if check:
        cases=[cases[index] for index in manifest["examples"][:2]]
    frames=defaultdict(list)
    for row in cases:
        frames[row["rgb"]].append(row)
    archives=load_archives()
    reference=json.loads((REFERENCE/"manifest.json").read_text())
    if archives["A"].manifest()["weights_sha256"]!=reference["weights"]["A"]["weights_sha256"]:
        raise RuntimeError("A weights differ from the audited predictions")
    test=reference["splits"]["official_test"]
    if sha256(test["path"])!=test["sha256"]:
        raise RuntimeError("Official TEST list changed")
    r1_model,_=attempt_load_one_weight(str(R1),device=device,fuse=True)
    r1_model.eval()
    a_model=archives["A"].model(device).eval()
    r1_data={**archives["A"].data,"val":test["path"],"resolution_ratio":1,"ir_size":[480,640]}
    a_data={**archives["A"].data,"val":test["path"]}
    validators={}
    loaders={}
    for group,data in (("R1",r1_data),("A",a_data)):
        folder=output/group
        folder.mkdir()
        validators[group],loaders[group]=validation_subset(replace(archives["A"],data=data),frames,device,folder)
    captures={group:{} for group in ("R1","A")}
    results=[]
    cutoff=manifest["threshold"]
    def input_capture(group):
        def hook(_module,inputs):
            captures[group]["RGB_P2"],captures[group]["IR_P2_fusion_input"]=inputs
        return hook
    def output_capture(group):
        def hook(_module,_inputs,value):
            captures[group]["FUSED_P2"]=value
        return hook
    def attenuation(region):
        def hook(_module,inputs):
            rgb,ir=inputs
            mask=region_weights([region],ir.shape[-2],ir.shape[-1],ir.device)[0]
            return rgb,ir*(1-.5*mask[None,None])
        return hook
    def person_hits(raw,truth,labels):
        return {target for label,score,target,_ in associate(raw[2],truth,labels,range(len(truth)))
                if label=="person" and target is not None and score>=cutoff}

    with ExitStack() as hooks,torch.inference_mode():
        for group,model in (("R1",r1_model),("A",a_model)):
            hooks.enter_context(model.fusion_convs["p2"].register_forward_pre_hook(input_capture(group)))
            hooks.enter_context(model.fusion_convs["p2"].register_forward_hook(output_capture(group)))
        for step,(batch_r1,batch_a) in enumerate(zip(loaders["R1"],loaders["A"],strict=True),1):
            raw={}
            features={}
            prepared={}
            for group,batch,model in (("R1",batch_r1,r1_model),("A",batch_a,a_model)):
                batch=validators[group].preprocess(batch)
                prepared[group]=validators[group]._prepare_batch(0,batch)
                if tuple(prepared[group]["ori_shape"])!=IMAGE_SIZE:
                    raise RuntimeError("Unexpected image geometry")
                captures[group].clear()
                raw[group]=trace_boxes(model(batch["img"]),prepared[group],validators[group],class_id=None)
                features[group]=dict(captures[group])
                if group=="A":
                    a_batch=batch
            image=batch_a["im_file"][0]
            if batch_r1["im_file"][0]!=image:
                raise RuntimeError("The two ratio loaders yielded different image orders")
            truth=prepared["A"]["bbox"].cpu()
            labels=prepared["A"]["cls"].cpu()
            original_hits=person_hits(raw["A"],truth,labels)
            for case in frames[image]:
                region=case["box"]
                r1_stats=feature_statistics(features["R1"],region)
                a_stats=feature_statistics(features["A"],region)
                raw_iou=box_iou(raw["A"][0],boxes_tensor([region],"cpu")).flatten()
                anchors=(raw_iou>=.99).nonzero(as_tuple=True)[0]
                if not len(anchors):
                    raise RuntimeError("Audited A candidate could not be reproduced")
                distances=(raw["A"][1][1,anchors]-case["score"]).abs()
                anchor=int(anchors[int(distances.argmin())])
                if float(distances.min())>.003:
                    raise RuntimeError("Audited candidate score differs from CPU/GPU replay")
                row={"case_id":case["id"],"rgb":image,"video":case["video"],
                     "annotation_review":case["annotation_review"],"candidate_score":case["score"],
                     "survives_raised_A_threshold":case["survives_raised_A_threshold"],
                     "A_original_same_anchor_score":float(raw["A"][1][1,anchor]),
                     "A_original_same_anchor_iou":float(raw_iou[anchor])}
                for group,statistics in (("R1",r1_stats),("A",a_stats)):
                    for layer,measurements in statistics.items():
                        row.update({f"{group}_{layer}_{key}":value for key,value in measurements.items()})
                    score,post=overlap_score(raw[group],region)
                    row[group+"_raw_region_person_score"]=score
                    row[group+"_post_region_person_score"]=post
                control,strength_ratio=control_region(region,truth.tolist(),
                    [item["box"] for item in frames[image]],features["A"]["IR_P2_fusion_input"],case["id"])
                row["control_box"]=json.dumps(control)
                row["control_to_candidate_ir_rms_ratio"]=strength_ratio
                for name,patch in (("candidate_ir_half",region),("control_ir_half",control)):
                    if patch is None:
                        for metric in ("same_anchor_score","same_anchor_iou","region_post_score","region_still_output",
                                       "person_gt_lost","person_gt_gained"):
                            row[f"A_{name}_{metric}"]=None
                        continue
                    with a_model.fusion_convs["p2"].register_forward_pre_hook(attenuation(patch)):
                        changed=trace_boxes(a_model(a_batch["img"]),prepared["A"],validators["A"],class_id=None)
                    overlap=box_iou(changed[0][anchor:anchor+1],boxes_tensor([region],"cpu"))
                    _,post=overlap_score(changed,region)
                    hits=person_hits(changed,truth,labels)
                    row[f"A_{name}_same_anchor_score"]=float(changed[1][1,anchor])
                    row[f"A_{name}_same_anchor_iou"]=float(overlap[0,0])
                    row[f"A_{name}_region_post_score"]=post
                    row[f"A_{name}_region_still_output"]=post is not None and post>=cutoff
                    row[f"A_{name}_person_gt_lost"]=len(original_hits-hits)
                    row[f"A_{name}_person_gt_gained"]=len(hits-original_hits)
                results.append(row)
            if step%25==0 or step==len(frames):
                print(f"P2 candidate replay: {step}/{len(frames)} frames",flush=True)
    write_csv(output/"per_candidate.csv",results)
    score_changes=[row["A_candidate_ir_half_same_anchor_score"]-row["A_original_same_anchor_score"] for row in results]
    control=[row for row in results if row["A_control_ir_half_same_anchor_score"] is not None]
    excess=[(row["A_candidate_ir_half_same_anchor_score"]-row["A_original_same_anchor_score"])-
            (row["A_control_ir_half_same_anchor_score"]-row["A_original_same_anchor_score"]) for row in control]
    ranks=[row["A_IR_P2_fusion_input_within_image_percentile"]-
           row["R1_IR_P2_fusion_input_within_image_percentile"] for row in results]
    summary={"split":"official_test","smoke_test":check,"frames":len(frames),"candidates":len(results),
             "candidate_review":"All regions are low-overlap candidates, annotation status remains unreviewed.",
             "intervention":"Fixed A, only IR argument at P2 fusion scaled by 0.5 inside the candidate region or an equal-size control.",
             "control_selection":"Annotation/candidate-excluding proposals, closest mean IR RMS energy from 96 deterministic positions",
             "weights_sha256":{"R1":sha256(R1),"A":archives["A"].manifest()["weights_sha256"]},
             "median_ir_percentile_A_minus_R1":median(ranks),
             "candidate_ir_percentile_higher_in_A":sum(value>0 for value in ranks),
             "median_same_anchor_score_change_after_candidate_ir_half":median(score_changes),
             "same_anchor_score_decreased":sum(value<0 for value in score_changes),
             "candidate_region_no_longer_output":sum(not row["A_candidate_ir_half_region_still_output"] for row in results),
             "matched_control_cases":len(control),
             "median_candidate_minus_control_score_effect":median(excess) if excess else None}
    write_json(output/"summary.json",summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review",type=Path,default=REVIEW)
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
        with TemporaryDirectory(prefix="fp_p2_check_") as temp:
            run(Path(temp),uuid,True,args.review)
        return
    output=Path(mkdtemp(prefix="p2_ir_region_probe_",dir=args.review))
    print(f"Output directory: {output}",flush=True)
    run(output,uuid,False,args.review)
    print(f"Completed: {output/'summary.json'}",flush=True)


if __name__=="__main__":
    main()

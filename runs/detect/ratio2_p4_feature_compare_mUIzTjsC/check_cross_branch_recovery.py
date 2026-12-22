"""Check which cross-layer input supports the archived recoveries of three layouts."""
import argparse
from collections import defaultdict, Counter
from contextlib import ExitStack
from pathlib import Path
import subprocess
from statistics import median
from tempfile import TemporaryDirectory, mkdtemp

from compare_cross_layouts import group_by_image,to_xyxy
from compare_all_cross_layouts import ROUTES
import evaluate_cross_layouts as archive_io
from evaluate_multi_cross_layouts import MISSING,loader_for
from evaluate_ab_cocoeval import write_json
from probe_fixed_r1_person_features import write_csv
from probe_cross_layout_semantics import stable_rank,test_focus
from trace_ab import BASE, IMAGE_SIZE, associate
from tools.ratio2_complement_runtime import configure_cuda_visibility,check_cuda_visibility

GROUPS=("P2P4_cross","P2P5_cross","K_P2cross")
CLASSES=("fire","person")
SUMMARY=BASE/"cross_layout_all16_C3dLU5/layout_summary.json"


def get_cases(model_names):
    import torch

    record=archive_io.read_json(SUMMARY)
    truth=archive_io.read_json(archive_io.REFERENCE/"official_test/ground_truth.json")
    boxes_all=group_by_image(truth["annotations"])
    streams={name:group_by_image(archive_io.read_json(Path(record["source_predictions"][name])))
             for name in ("R1","A","A_P2cross","P2P4_cross",*filter(lambda n:n!="P2P4_cross",model_names))}
    points={row["group"]:{label:row[f"{label}_threshold"] for label in CLASSES} for row in record["layouts"]}
    points["R1"]={"fire":.26244789361953735,"person":.2510126531124115}
    hits={name:set() for name in streams}
    rows={}
    low,fire=test_focus()
    for image in truth["images"]:
        image_id,frame=image["id"],image["file_name"]
        annotations=boxes_all[image_id]
        if not annotations:
            continue
        boxes=torch.tensor([to_xyxy(row["bbox"]) for row in annotations],dtype=torch.float32).reshape(-1,4)
        labels=torch.tensor([row["category_id"]-1 for row in annotations],dtype=torch.int64)
        for i,row in enumerate(annotations):
            w,h=row["bbox"][2:]
            key=(image_id,i)
            rows[key]={"rgb":frame,"target_index":i,"label":CLASSES[row["category_id"]-1],
                       "video":Path(frame).stem.split("_frame_")[0],"short_edge":min(w,h),"area":w*h,
                       "low_33":(frame,i) in low,"fire_69":(frame,i) in fire}
        for name, predictions in streams.items():
            pred=torch.tensor([(*to_xyxy(row["bbox"]),row["score"],row["category_id"]-1)
                               for row in predictions[image_id]],dtype=torch.float32).reshape(-1,6)
            for label,score,i,_ in associate(pred,boxes,labels,range(len(annotations))):
                if i is not None and score>=points[name][label]:
                    hits[name].add((image_id,i))
    return rows,hits,points


def select(rows,hits,layout,check):
    reference="P2P4_cross" if layout=="K_P2cross" else "A_P2cross"
    recovered=(hits["R1"]-hits["A"]) & hits[layout]
    extra=hits[layout]-hits[reference]-recovered
    stable=hits["A"] & hits[reference] & hits[layout]
    output=[]
    used=set()
    for label in CLASSES:
        main=sorted(key for key in recovered if rows[key]["label"]==label)
        others=sorted((key for key in extra if rows[key]["label"]==label),
                      key=lambda key:stable_rank(f"{layout}/{key}"))[:20]
        if check:
            main,others=main[:1],others[:1]
        for cohort,keys in (("resolution_loss_recovered",main),("extra_vs_parent",others)):
            for key in keys:
                output.append({**rows[key],"cohort":cohort})
        options={key for key in stable if rows[key]["label"]==label}
        for key in main[:12] if not check else main:
            target=rows[key]
            matched=min(options-used,key=lambda id:(rows[id]["video"]!=target["video"],
                        abs(rows[id]["short_edge"]-target["short_edge"]),id))
            used.add(matched)
            output.append({**rows[matched],"cohort":"stable"})
    if not output:
        raise RuntimeError(f"No recovered cases found for {layout}")
    return output


def run_layout(layout,archive,cases,device,output,thresholds,p5_context):
    import torch
    import torch.nn.functional as F
    from ultralytics.utils.metrics import box_iou
    from ultralytics.utils.ops import scale_boxes,xywh2xyxy

    frames=defaultdict(list)
    for row in cases:
        frames[row["rgb"]].append(row)
    path=Path(archive_io.read_json(archive_io.REFERENCE/"manifest.json")["splits"]["official_test"]["path"])
    root=(Path(archive.data["path"])/archive.data["rgb_dir"]).resolve()
    wanted={Path(f).relative_to(root).with_suffix("").as_posix() for f in frames}
    keys=[line for line in path.read_text().splitlines() if line in wanted]
    if len(keys)!=len(wanted):
        raise RuntimeError("Some cases are outside the official TEST list")
    folder=output/layout
    folder.mkdir()
    subset=folder/"frames.txt"
    subset.write_text("\n".join(keys)+"\n")
    validator,loader=loader_for(subset,archive.data,folder,4,device)
    model=archive.model(device).eval()
    archive_io.verify_routing(layout,model)
    validator.init_metrics(model)
    changes=ROUTES[layout]
    active=()
    transform="coarse"
    results=[]
    with ExitStack() as context, torch.inference_mode():
        for stage in changes:
            def coarse(_module,inputs,stage=stage):
                rgb,ir=inputs
                if tuple(ir.shape[-2:])!=tuple(rgb.shape[-2:]):
                    raise RuntimeError(f"{layout}/{stage} is not a native-grid cross route")
                if stage in active:
                    if transform=="mean":
                        ir=ir.mean(dim=(-2,-1),keepdim=True).expand_as(ir).contiguous()
                    elif transform=="shift":
                        ir=torch.roll(ir,(ir.shape[-2]//2, ir.shape[-1]//2),dims=(-2,-1))
                    else:
                        height,width=ir.shape[-2:]
                        padded=F.pad(ir,(0,width%2,0,height%2),mode="replicate")
                        restored=F.interpolate(F.avg_pool2d(padded,2,2),size=padded.shape[-2:],
                                               mode="bilinear",align_corners=False)
                        ir=restored[:,:,:height,:width]
                return rgb,ir
            context.enter_context(model.fusion_convs[stage].register_forward_pre_hook(coarse))
        for batch in loader:
            batch=validator.preprocess(batch)
            active=()
            base=model(batch["img"])[0]
            native=validator.postprocess(base.clone())
            def match(post,prepared):
                pred=validator._prepare_pred(post,prepared).cpu()
                target=prepared["bbox"].cpu()
                labels=prepared["cls"].cpu()
                return {int(index):(score,iou) for _,score,index,iou in
                        associate(pred,target,labels,range(len(labels))) if index is not None}
            info=[]
            for i,image in enumerate(batch["im_file"]):
                image=str(Path(image).resolve())
                p=validator._prepare_batch(i,batch)
                if tuple(p["ori_shape"])!=IMAGE_SIZE or tuple(p["imgsz"])!=IMAGE_SIZE:
                    raise RuntimeError("P2 fusion input geometry changed")
                cohort=frames[image]
                index=[row["target_index"] for row in cohort]
                target=p["bbox"][index]
                labels=p["cls"][index].long()
                if labels.tolist()!=[CLASSES.index(row["label"]) for row in cohort]:
                    raise RuntimeError("Archived indices no longer reference the same classes")
                ref_box=scale_boxes(p["imgsz"],xywh2xyxy(base[i,:4].T),p["ori_shape"],ratio_pad=p["ratio_pad"])
                ref_iou=box_iou(ref_box,target)
                eligible=ref_iou>=.50
                ref_score=base[i,4:,:][labels].T
                best=torch.where(eligible.any(0),ref_score.masked_fill(~eligible,-1).argmax(0),ref_iou.argmax(0))
                info.append((p,cohort,index,target,labels,ref_iou,ref_score,best,match(native[i],p)))
            variants=[(condition,kind) for kind in ("coarse",)
                      for condition in [*((stage,) for stage in changes),changes]]
            if p5_context:
                variants=[(("p5",),kind) for kind in ("coarse","mean","shift")]
            for active,transform in variants:
                treatment="+".join(active).upper() + ("" if transform=="coarse" else "_" + transform)
                raw=model(batch["img"])[0]
                post=validator.postprocess(raw.clone())
                # Restore native classification or native geometry in the perturbed output.
                restore_scores=torch.cat((raw[:,:4],base[:,4:]),dim=1)
                restore_boxes=torch.cat((base[:,:4],raw[:,4:]),dim=1)
                score_post=validator.postprocess(restore_scores)
                box_post=validator.postprocess(restore_boxes)
                for i,(p,cohort,index,target,labels,ref_iou,ref_score,best,ref_hits) in enumerate(info):
                    coarse_box=scale_boxes(p["imgsz"],xywh2xyxy(raw[i,:4].T),p["ori_shape"],ratio_pad=p["ratio_pad"])
                    overlap=box_iou(coarse_box,target)
                    score=raw[i,4:,:][labels].T
                    hit_sets=[match(values[i],p) for values in (post,score_post,box_post)]
                    for j,row in enumerate(cohort):
                        a=int(best[j])
                        cutoff=thresholds[row["label"]]
                        native_hit=ref_hits.get(index[j],(-1.,-1.))[0]>=cutoff
                        is_kept,with_score,with_box=[
                            hits.get(index[j],(-1.,-1.))[0]>=cutoff for hits in hit_sets]
                        results.append({**row,"layout":layout,"coarsened":treatment,"native_match":native_hit,
                                        "coarse_match":is_kept,"restore_scores_matches":with_score,
                                        "restore_boxes_matches":with_box,"threshold":cutoff,
                                        "score_delta":float(score[a,j]-ref_score[a,j]),
                                        "iou_delta":float(overlap[a,j]-ref_iou[a,j])})
    return results


def summarize(data):
    output=[]
    for group,rows in sorted(data.items()):
        sample=[row for row in rows if row["native_match"]]
        lost=[row for row in sample if not row["coarse_match"]]
        causes=Counter(("either" if r["restore_scores_matches"] and r["restore_boxes_matches"] else
                        "scores" if r["restore_scores_matches"] else "boxes" if r["restore_boxes_matches"]
                        else "both_needed") for r in lost)
        output.append(dict(zip(("layout","coarsened","label","cohort"),group,strict=True))|{
            "cases":len(rows),"native_hits":len(sample),"coarse_hits":len(sample)-len(lost),
            "lost_after_coarsening":len(lost),"rescue_by_restoring":dict(causes),
            "score_delta_median":median([r["score_delta"] for r in sample]) if sample else None,
            "iou_delta_median":median([r["iou_delta"] for r in sample]) if sample else None,
        })
    return output


def run(output,uuid,check,groups,p5_context=False):
    import torch

    torch.set_num_threads(2)
    if uuid:
        check_cuda_visibility(uuid,torch.cuda.device_count())
    device=torch.device("cuda:0" if uuid else "cpu")
    archive_io.LAYOUTS.update(MISSING)
    archive=archive_io.detector_archives()
    rows,hits,points=get_cases(groups)
    print("Archived case membership loaded",flush=True)
    result=[]
    for name in groups:
        selected=select(rows,hits,name,check)
        cases=run_layout(name,archive[name],selected,device,output,points[name],p5_context)
        result.extend(cases)
        print(f"COMPLETE {name}: {len(selected)} targets",flush=True)
    write_csv(output/"branch_cases.csv", result)
    accum=defaultdict(list)
    for row in result:
        accum[row["layout"],row["coarsened"],row["label"],row["cohort"]].append(row)
    write_json(output/"branch_summary.json",{"groups":groups,"gpu_uuid":uuid,"smoke_test":check,
        "perturbation":"Average-pool one native IR branch then bilinear restore, with replicate padding and cropping for odd edges. Also coarsen all crossed entrances jointly.",
        "p5_context":p5_context,
        "cohorts":"R1 hit and A missed then layout hit; extra gains vs previous layout (P2 or P2+P4) excluding primary; stable video/size-matched controls.",
        "scores_and_boxes":"For targets removed by the perturbation, reapply NMS after substituting only native scores or only native boxes back into the perturbed outputs.",
        "results":summarize(accum)})
    print(f"Branch replay complete: {output}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--gpu",type=int,choices=range(4))
    parser.add_argument("--allow-shared-gpu",action="store_true")
    parser.add_argument("--groups",nargs="+",choices=GROUPS,default=list(GROUPS))
    parser.add_argument("--p5-context",action="store_true")
    args=parser.parse_args()
    if args.p5_context and args.groups!=["P2P5_cross"]:
        parser.error("--p5-context is defined for P2P5_cross")
    uuid=subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=uuid","--format=csv,noheader"],
                                  text=True).strip() if args.gpu is not None else None
    configure_cuda_visibility(uuid,args.allow_shared_gpu,cpu=uuid is None)
    if args.check:
        with TemporaryDirectory(prefix="cross_branch_check_") as folder:
            run(Path(folder),uuid,True,args.groups,args.p5_context)
    else:
        out=Path(mkdtemp(prefix="cross_branch_what_",dir=BASE))
        print(f"Output: {out}",flush=True)
        run(out,uuid,False,args.groups,args.p5_context)

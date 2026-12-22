"""Diagnose 1:1 -> 2:1 same-layer detection changes on all official TEST targets."""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import csv
import json
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory, mkdtemp

from probe_p3_ir_detail import validation_subset
from run import associate, short_band
from trace_ab import BASE, IMAGE_SIZE, load_archives, trace_boxes, trace_target
from trace_resolution_chain_test import REFERENCE, R1
from tools.ratio2_complement_runtime import configure_cuda_visibility, check_cuda_visibility

CHAIN = BASE / "resolution_chain_test_6xgr2gkz"
GROUPS = ("R1", "A")
LABELS = ("fire", "person")


def write_json(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def read_targets():
    with (CHAIN/"per_target_chain.csv").open(encoding="utf-8-sig",newline="") as file:
        rows=list(csv.DictReader(file))
    for row in rows:
        for group in GROUPS:
            row[f"{group}_detected"]=row[f"{group}_detected"]=="True"
            for metric in ("score","iou"):
                key=f"{group}_{metric}"
                row[key]=float(row[key]) if row[key] else None
        for key in ("x1","y1","x2","y2","short_edge_px"):
            row[key]=float(row[key])
        row["target_index"]=int(row["target_index"])
        row["short_band"]=short_band(row["short_edge_px"])
        area=(row["x2"]-row["x1"])*(row["y2"]-row["y1"])
        row["area_band"]="small_lt_32sq" if area<1024 else "medium_32sq_to_96sq" if area<9216 else "large_ge_96sq"
        r1,a=row["R1_detected"],row["A_detected"]
        row["resolution_outcome"]={(True,True):"both_hit",(False,False):"both_miss",
                                   (True,False):"lost",(False,True):"gained"}[r1,a]
    summary=json.loads((CHAIN/"chain_summary.json").read_text())
    cutoffs={label:{group:summary["classes"][label]["working_points_all_sizes"][group]["confidence"]
                   for group in GROUPS} for label in LABELS}
    return rows,summary,cutoffs


def population_summary(rows):
    common=[row for row in rows if row["resolution_outcome"]=="both_hit"]
    changes=[row["A_iou"]-row["R1_iou"] for row in common]
    return {
        "targets":len(rows),
        "detected":{group:sum(row[f"{group}_detected"] for row in rows) for group in GROUPS},
        "outcomes":dict(Counter(row["resolution_outcome"] for row in rows)),
        "common_detection_iou_change_median":median(changes) if changes else None,
        "common_detections_R1_iou_ge_075_A_lt_075":sum(row["R1_iou"]>=.75 and row["A_iou"]<.75 for row in common),
        "common_detections_R1_iou_lt_075_A_ge_075":sum(row["R1_iou"]<.75 and row["A_iou"]>=.75 for row in common),
    }


def reason_summary(rows,cutoffs):
    outcome=rows[0]["resolution_outcome"]
    missed="A" if outcome=="lost" else "R1"
    detected="R1" if outcome=="lost" else "A"
    paired=[row for row in rows if row["R1_raw_qualified_score"] is not None and row["A_raw_qualified_score"] is not None]
    changes=[row["A_raw_qualified_score"]-row["R1_raw_qualified_score"] for row in paired]
    return {
        "targets":len(rows),"missed_group":missed,
        "miss_reasons":dict(Counter(row[f"{missed}_raw_reason"] for row in rows)),
        "paired_qualified_raw_boxes":len(paired),
        "median_qualified_raw_score_A_minus_R1":median(changes) if changes else None,
        "qualified_raw_score_A_lower":sum(delta<0 for delta in changes),
        "median_raw_max_iou_A_minus_R1":median(row["A_raw_max_iou"]-row["R1_raw_max_iou"] for row in rows),
        "missed_raw_score_passes_other_model_cutoff_but_not_own":sum(
            row[f"{missed}_raw_qualified_score"] is not None
            and cutoffs[detected]<=row[f"{missed}_raw_qualified_score"]<cutoffs[missed] for row in rows),
        "replay_disagreements":sum(
            row[f"{group}_replayed_detection"]!=row[f"{group}_detected"] for row in rows for group in GROUPS),
    }


def run(output,uuid,check):
    import torch
    from ultralytics.nn.tasks import attempt_load_one_weight
    from ultralytics.utils.metrics import box_iou
    from tools.run_ratio2_extensions import sha256

    torch.set_num_threads(2)
    if uuid:
        check_cuda_visibility(uuid,torch.cuda.device_count())
    device=torch.device("cuda:0" if uuid else "cpu")
    rows,chain,cutoffs=read_targets()
    archives=load_archives()
    manifest=json.loads((CHAIN/"manifest.json").read_text())
    reference=json.loads((REFERENCE/"manifest.json").read_text())
    if sha256(R1)!=manifest["R1_weights_sha256"]:
        raise RuntimeError("The archived 1:1 weights have changed")
    if archives["A"].manifest()["weights_sha256"]!=reference["weights"]["A"]["weights_sha256"]:
        raise RuntimeError("The archived 2:1 A weights have changed")
    test=reference["splits"]["official_test"]
    if sha256(test["path"])!=test["sha256"] or sha256(test["path"])!=manifest["test_sha256"]:
        raise RuntimeError("Official TEST image list changed")

    changed=[row for row in rows if row["resolution_outcome"] in {"lost","gained"}]
    if check:
        representatives={}
        for row in changed:
            representatives.setdefault((row["class"],row["resolution_outcome"]),row["rgb"])
        chosen=set(representatives.values())
        changed=[row for row in changed if row["rgb"] in chosen]
    frames=defaultdict(list)
    for row in changed:
        frames[row["rgb"]].append(row)
    for group in GROUPS:
        ratio=1 if group=="R1" else 2
        data={**archives["A"].data,"resolution_ratio":ratio,
              "ir_size":[480//ratio,640//ratio],"val":test["path"]}
        folder=output/group
        folder.mkdir()
        # The two datasets deliberately retain their own archived IR input preparation.
        validator,loader=validation_subset(replace(archives["A"],data=data),frames,device,folder)
        if group=="R1":
            model,_=attempt_load_one_weight(str(R1),device=device,fuse=True)
        else:
            model=archives["A"].model(device)
        model.eval()
        if model.resolution_ratio!=ratio or model.fusion_type!="concat":
            raise RuntimeError("Unexpected same-layer model configuration")
        with torch.inference_mode():
            for step,batch in enumerate(loader,1):
                batch=validator.preprocess(batch)
                prepared=validator._prepare_batch(0,batch)
                if tuple(prepared["ori_shape"])!=IMAGE_SIZE or tuple(prepared["imgsz"])!=IMAGE_SIZE:
                    raise RuntimeError("Unexpected TEST image geometry")
                image=batch["im_file"][0]
                truth,labels=prepared["bbox"].cpu(),prepared["cls"].cpu()
                boxes,scores,after=trace_boxes(model(batch["img"]),prepared,validator,class_id=None)
                matched={
                    index:(score,iou) for label,score,index,iou
                    in associate(after,truth,labels,range(len(truth)))
                    if index is not None and score>=cutoffs[label][group]
                }
                for row in frames[image]:
                    index=row["target_index"]
                    class_id=LABELS.index(row["class"])
                    expected=torch.tensor([row[key] for key in ("x1","y1","x2","y2")])
                    if int(labels[index])!=class_id or float((truth[index]-expected).abs().max())>.002:
                        raise RuntimeError("Archived target differs from replayed annotation")
                    values=trace_target(boxes,scores[class_id],after,truth[index],
                                        cutoffs[row["class"]][group],index in matched,class_id=class_id)
                    overlap=box_iou(boxes,truth[index:index+1]).flatten()
                    strict=overlap>=.75
                    row[f"{group}_raw_reason"]=values["reason"]
                    row[f"{group}_raw_qualified_score"]=values[f'raw_best_{row["class"]}_score_with_iou_ge_050']
                    row[f"{group}_raw_max_iou"]=values["raw_max_iou"]
                    row[f"{group}_raw_score_with_iou_ge_075"]=float(scores[class_id,strict].max()) if strict.any() else None
                    row[f"{group}_replayed_detection"]=index in matched
                if step%30==0 or step==len(frames):
                    print(f"{group}: {step}/{len(frames)} changed-target frame pairs",flush=True)
        del model
    with (output/"changed_targets_raw.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(changed[0]))
        writer.writeheader()
        writer.writerows(changed)

    summary={
        "split":"official_test","all_test_pairs":chain["images"],"replayed_frames":len(frames),
        "replayed_targets":len(changed),"matching_iou":.5,"source":str(CHAIN),"smoke_test":check,
        "weights_sha256":{"R1":sha256(R1),"A":archives["A"].manifest()["weights_sha256"]},
        "interpretation":"Independently trained checkpoints. Working-point IoU changes describe selected detections, not COCO AP75.",
        "classes":{},
    }
    for label in LABELS:
        targets=[row for row in rows if row["class"]==label]
        trace=[row for row in changed if row["class"]==label]
        by_direction=defaultdict(list)
        by_video_direction=defaultdict(list)
        by_short_direction=defaultdict(list)
        by_area_direction=defaultdict(list)
        for row in trace:
            direction=row["resolution_outcome"]
            by_direction[direction].append(row)
            by_video_direction[(row["video"],direction)].append(row)
            by_short_direction[(row["short_band"],direction)].append(row)
            by_area_direction[(row["area_band"],direction)].append(row)
        summary["classes"][label]={
            "fp_budget":chain["classes"][label]["common_fp_budget"],"frozen_thresholds":cutoffs[label],
            "all_sizes":population_summary(targets),
            "by_short_band":{band:population_summary([row for row in targets if row["short_band"]==band])
                             for band in sorted({row["short_band"] for row in targets})},
            "by_video":{video:population_summary([row for row in targets if row["video"]==video])
                        for video in sorted({row["video"] for row in targets})},
            "raw_diagnosis":{direction:reason_summary(group,cutoffs[label]) for direction,group in sorted(by_direction.items())},
            "raw_diagnosis_by_video":[{"video":video,"direction":direction,**reason_summary(group,cutoffs[label])}
                                      for (video,direction),group in sorted(by_video_direction.items())],
            "raw_diagnosis_by_short_band":[{"short_band":band,"direction":direction,**reason_summary(group,cutoffs[label])}
                                           for (band,direction),group in sorted(by_short_direction.items())],
            "raw_diagnosis_by_area":[{"area_band":band,"direction":direction,**reason_summary(group,cutoffs[label])}
                                    for (band,direction),group in sorted(by_area_direction.items())],
        }
    write_json(output/"summary.json",summary)
    print(json.dumps({label:value["raw_diagnosis"] for label,value in summary["classes"].items()},indent=2),flush=True)
    if any(row[f"{group}_replayed_detection"]!=row[f"{group}_detected"] for row in changed for group in GROUPS):
        raise RuntimeError("Replay differs from archived detections. Review disagreements before interpretation.")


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
        with TemporaryDirectory(prefix="resolution_loss_check_") as temp:
            run(Path(temp),uuid,True)
        return
    output=Path(mkdtemp(prefix="resolution_loss_raw_",dir=BASE))
    print(f"Output directory: {output}",flush=True)
    run(output,uuid,False)
    print(f"Completed: {output/'summary.json'}",flush=True)


if __name__=="__main__":
    main()

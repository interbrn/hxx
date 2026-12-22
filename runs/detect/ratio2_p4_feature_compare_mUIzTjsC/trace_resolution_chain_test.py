"""Trace the archived 1:1 baseline -> current A -> B on the same official TEST."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory, mkdtemp

import evaluate_ab_cocoeval as evaluator
from compare_ab_coco_predictions import group_by_image, to_xyxy
from run import associate, at_budget, fixed_fp
from trace_ab import BASE, GROUPS, ROOT, load_archives
from tools.ratio2_complement_runtime import configure_cuda_visibility, check_cuda_visibility

REFERENCE = BASE / "ab_cocoeval_val_test_h4twpktl"
R1 = ROOT / "artifacts/rgbt3m_protocol_a_20261125_e100_raw_ir/concat_1to1/weights/best.pt"
CHAIN = ("R1", "A", "B")
LABELS = ("fire", "person")


def summarize(rows):
    lost = [row for row in rows if row["R1_detected"] and not row["A_detected"]]
    cross_recovered = [row for row in rows if not row["A_detected"] and row["B_detected"]]
    restored = sum(row["B_detected"] for row in lost)
    return {
        "targets": len(rows),
        "detected": {group:sum(row[f"{group}_detected"] for row in rows) for group in CHAIN},
        "lost_from_R1_to_A": len(lost),
        "of_those_restored_by_B": restored,
        "of_those_still_missed_by_B": len(lost)-restored,
        "recovered_from_A_to_B": len(cross_recovered),
        "cross_recoveries_also_detected_by_R1": sum(row["R1_detected"] for row in cross_recovered),
        "lost_from_A_to_B": sum(row["A_detected"] and not row["B_detected"] for row in rows),
    }


def compare(output):
    import torch

    original = REFERENCE / "official_test"
    truth_data = json.loads((original/"ground_truth.json").read_text())
    new_truth = json.loads((output/"ground_truth.json").read_text())
    if new_truth != truth_data:
        raise RuntimeError("1:1 replay did not reproduce the scored TEST images and annotation order")
    predictions = {
        "R1": group_by_image(json.loads((output/"R1_predictions.json").read_text())),
        **{group:group_by_image(json.loads((original/f"{group}_predictions.json").read_text())) for group in GROUPS},
    }
    truth = group_by_image(truth_data["annotations"])
    events = {group:{label:[] for label in LABELS} for group in CHAIN}
    targets = {}
    for image in truth_data["images"]:
        image_id=image["id"]
        annotations=truth[image_id]
        boxes=torch.tensor([to_xyxy(item["bbox"]) for item in annotations],dtype=torch.float32).reshape(-1,4)
        classes=torch.tensor([item["category_id"]-1 for item in annotations],dtype=torch.int64)
        for index,item in enumerate(annotations):
            box=to_xyxy(item["bbox"])
            targets[(image_id,index)]={
                "rgb":image["file_name"],"image_id":image_id,"target_index":index,
                "class":LABELS[item["category_id"]-1],"video":Path(image["file_name"]).stem.split("_frame_")[0],
                "x1":box[0],"y1":box[1],"x2":box[2],"y2":box[3],
                "short_edge_px":min(item["bbox"][2:]),
            }
        for group in CHAIN:
            after=torch.tensor([
                (*to_xyxy(pred["bbox"]),pred["score"],pred["category_id"]-1)
                for pred in predictions[group][image_id]
            ],dtype=torch.float32).reshape(-1,6)
            for label,score,index,iou in associate(after,boxes,classes,range(len(annotations))):
                events[group][label].append((score,(image_id,index) if index is not None else None,iou))
    summary={"split":"official_test","images":len(truth_data["images"]),"matching_iou":.5,
             "budget_reference_confidence":.25,"classes":{}}
    for label in LABELS:
        fp={group:fixed_fp(events[group][label]) for group in CHAIN}
        budget=min(fp.values())
        points,hits={},{}
        for group in CHAIN:
            points[group],hits[group]=at_budget(events[group][label],budget)
        rows=[]
        for key,row in targets.items():
            if row["class"]!=label:
                continue
            for group in CHAIN:
                row[f"{group}_detected"]=key in hits[group]
                row[f"{group}_score"],row[f"{group}_iou"]=hits[group].get(key,(None,None))
            rows.append(row)
        short=[row for row in rows if 8<=round(row["short_edge_px"],3)<16]
        video_rows=defaultdict(list)
        for row in short:
            video_rows[row["video"]].append(row)
        summary["classes"][label]={
            "fp_at_025":fp,"common_fp_budget":budget,"working_points_all_sizes":points,
            "all_sizes":summarize(rows),"short_edge_8to16":summarize(short),
            "short_edge_8to16_by_video":{video:summarize(group) for video,group in sorted(video_rows.items())},
        }
    with (output/"per_target_chain.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(next(iter(targets.values()))))
        writer.writeheader()
        writer.writerows(targets.values())
    evaluator.write_json(output/"chain_summary.json",summary)
    for label,values in summary["classes"].items():
        print(label,json.dumps({key:values[key] for key in (
            "common_fp_budget","working_points_all_sizes","short_edge_8to16")},ensure_ascii=False),flush=True)


def run(output,uuid,check):
    import torch
    from ultralytics.nn.tasks import attempt_load_one_weight
    from tools.run_ratio2_extensions import sha256

    torch.set_num_threads(2)
    if uuid:
        check_cuda_visibility(uuid,torch.cuda.device_count())
    device=torch.device("cuda:0" if uuid else "cpu")
    reference=json.loads((REFERENCE/"manifest.json").read_text())
    archives=load_archives()
    for group,archive in archives.items():
        if archive.manifest()["weights_sha256"]!=reference["weights"][group]["weights_sha256"]:
            raise RuntimeError("Current A/B weights differ from the scored TEST archive")
    test=Path(reference["splits"]["official_test"]["path"])
    if sha256(test)!=reference["splits"]["official_test"]["sha256"]:
        raise RuntimeError("Official TEST list changed")
    model,_=attempt_load_one_weight(str(R1),device=device,fuse=True)
    model.eval()
    if model.names!={0:"fire",1:"person"} or model.fusion_type!="concat" or model.resolution_ratio!=1:
        raise RuntimeError("Expected the archived 1:1 same-layer concatenation baseline")
    data={**archives["A"].data,"resolution_ratio":1,"ir_size":[480,640],"test":str(test)}
    evaluator.write_json(output/"manifest.json",{
        "reference":str(REFERENCE),"R1_weights":str(R1),"R1_weights_sha256":sha256(R1),
        "test_sha256":sha256(test),"smoke_test":check,"gpu_uuid":uuid,
        "data":data,
        "interpretation":"Archived 1:1 and current A were independently trained. The intermediate A is identical for both transitions.",
    })
    evaluator.evaluate_split(output,"official_test",test,data,{"R1":model},device,check,groups=("R1",))
    if not check:
        compare(output)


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
    uuid=subprocess.check_output([
        "nvidia-smi","-i",str(args.gpu),"--query-gpu=uuid","--format=csv,noheader"
    ],text=True).strip() if args.gpu is not None else None
    configure_cuda_visibility(uuid,args.allow_shared_gpu,cpu=uuid is None)
    if args.check:
        with TemporaryDirectory(prefix="resolution_chain_check_") as temp:
            run(Path(temp),uuid,True)
        print("CPU loader and COCOeval check completed.",flush=True)
        return
    output=Path(mkdtemp(prefix="resolution_chain_test_",dir=BASE))
    print(f"Output directory: {output}",flush=True)
    run(output,uuid,False)
    print(f"Completed: {output/'chain_summary.json'}",flush=True)


if __name__=="__main__":
    main()

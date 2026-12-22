"""Compare the two existing Protocol A VAL layouts that differ at P4."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
from itertools import groupby
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.ratio2_complement_runtime import (
    EVAL_CONF, EVAL_IOU, MAX_DET, check_cuda_visibility, configure_cuda_visibility,
)

GROUPS = ("A_P2cross", "P2P4_cross")
STAGES = ("RGB_P4", "IR_P4_upsampled", "IR_P3_native")
CLASSES = ("fire", "person")
OUTCOMES = ("recovered", "lost", "both_hit", "both_miss")
COUNT_CONFIDENCE = 0.25
MATCH_IOU = 0.5
IMAGE_SIZE = (480, 640)


def load_archives():
    from tools.ratio2_ab_diagnostics import load_data
    from tools.run_ratio2_complements import ArchivedDetector
    from tools.run_ratio2_extensions import sha256, verify_data_contract

    path = ROOT / "runs/detect/protocol_a_test38_ki078tab/run_manifest.json"
    recorded = json.loads(path.read_text(encoding="utf-8"))["weights"]
    split_dir = ROOT / "splits/rgbt3m_protocol_a"
    canonical = {key: sha256(split_dir / f"{key}.txt") for key in ("train", "val")}
    archives = {}
    for group in GROUPS:
        original = recorded[group]
        weights = Path(original["path"]).resolve(strict=True)
        if sha256(weights) != original["sha256"]:
            raise RuntimeError(f"{group} weight differs from the recorded run")
        training = json.loads(Path(original["training_manifest"]).read_text(encoding="utf-8"))
        config = Path(training["data_config"])
        data = load_data(config, Path(training["data_root"]).resolve(strict=True))
        verify_data_contract(data, training["resolved_data"])
        hashes = {key: sha256(data[key]) for key in ("train", "val")}
        if data["names"] != {0: "fire", 1: "person"} or hashes != canonical:
            raise RuntimeError(f"{group} does not match the archived Protocol A split or classes")
        archives[group] = ArchivedDetector(config, data, weights, hashes)
    archives[GROUPS[0]].compatible_with(archives[GROUPS[1]])
    return archives


def capture_p4_inputs(model, hooks):
    captured = {}

    def save(key):
        def capture(_module, _args, output):
            captured[key] = output.detach()
        return capture

    for backbone, stage, name in (
        (model.backbone_rgb, "p4", "RGB_P4"),
        (model.backbone_ir, "p4", "IR_P4_native"),
        (model.backbone_ir, "p3", "IR_P3_native"),
    ):
        layer = backbone[model.FUSION_LAYER_INDICES[stage]]
        hooks.enter_context(layer.register_forward_hook(save(name)))
    return captured


def response_maps(captured):
    from torch.nn import functional as F

    raw = {**captured, "IR_P4_upsampled": F.interpolate(
        captured["IR_P4_native"], size=(30, 40), mode="bilinear", align_corners=False,
    )}
    if tuple(captured["IR_P4_native"].shape[-2:]) != (15, 20):
        raise RuntimeError("Unexpected native IR P4 grid")
    if any(tuple(raw[key].shape[-2:]) != (30, 40) for key in STAGES):
        raise RuntimeError("The P4 maps must be on the same 40×30 grid")
    return {key: raw[key][0].float().square().mean(dim=0).sqrt().cpu().numpy() for key in STAGES}


def cell_weights(box):
    import numpy as np

    x1,y1,x2,y2 = box
    x_edges = np.linspace(0, 640, 41)
    y_edges = np.linspace(0, 480, 31)
    x = np.maximum(0, np.minimum(x2, x_edges[1:]) - np.maximum(x1, x_edges[:-1]))
    y = np.maximum(0, np.minimum(y2, y_edges[1:]) - np.maximum(y1, y_edges[:-1]))
    return y[:, None] * x[None, :]


def neighborhood_masks(boxes):
    import numpy as np

    targets = [cell_weights(box) for box in boxes]
    excluded = np.logical_or.reduce([target > 0 for target in targets]) if targets else None
    for box, target in zip(boxes, targets, strict=True):
        x1,y1,x2,y2 = box
        dx,dy = max(24, (x2-x1)/2), max(24, (y2-y1)/2)
        background = cell_weights((x1-dx,y1-dy,x2+dx,y2+dy))
        background[excluded] = 0
        yield target, background


def rank_contrast(response, target, background):
    """Weighted probability that a target grid cell outranks a local background cell."""
    import numpy as np

    positive = target > 0
    negative = background > 0
    if not positive.any() or not negative.any():
        return None
    scores = response[negative]
    order = np.argsort(scores)
    sorted_scores = scores[order]
    cumulative = np.r_[0.0, np.cumsum(background[negative][order])]
    left = np.searchsorted(sorted_scores, response[positive], side="left")
    right = np.searchsorted(sorted_scores, response[positive], side="right")
    ranks = (cumulative[left] + cumulative[right]) / (2*cumulative[-1])
    return float(np.average(ranks, weights=target[positive]))


def short_band(value):
    for limit in (4,8,16,32):
        if round(value,3)<limit:
            return {4:"<4",8:"4-<8",16:"8-<16",32:"16-<32"}[limit]
    return ">=32"


def associate(pred, truth, cls, indices):
    """Match one-to-one by descending confidence, preserving target identity."""
    from ultralytics.utils.metrics import box_iou

    for class_id, label in enumerate(CLASSES):
        predictions = pred[pred[:, 5] == class_id]
        local = [i for i, value in enumerate(cls.tolist()) if value == class_id]
        overlaps = box_iou(predictions[:, :4], truth[local])
        for p in predictions[:, 4].argsort(descending=True).tolist():
            confidence = float(predictions[p,4])
            if local:
                best, j = overlaps[p].max(dim=0)
                if best >= MATCH_IOU:
                    target = indices[local[int(j)]]
                    yield label, confidence, target, float(best)
                    overlaps[:, j] = -1
                    continue
            yield label, confidence, None, None


def picture_map(amplitude):
    import numpy as np

    low, high = np.percentile(amplitude, [25,95])
    return np.rint(255*np.clip((amplitude-low)/max(high-low,1e-8),0,1)).astype(np.uint8)


def at_budget(events, budget):
    """Choose a confidence threshold without exceeding the shared candidate cap."""
    ranked = sorted((e for e in events if e[0]>=COUNT_CONFIDENCE), key=lambda e:e[0], reverse=True)
    hits, false_positives = {}, 0
    threshold = 1.0
    for score, ties in groupby(ranked, key=lambda e:e[0]):
        block = list(ties)
        added_fp = sum(target is None for _,target,_ in block)
        if false_positives+added_fp>budget:
            break
        false_positives += added_fp
        hits.update({target:(conf,iou) for conf,target,iou in block if target is not None})
        threshold=score
    return {"confidence":threshold,"fp_candidates":false_positives,"matched":len(hits)}, hits


def fixed_fp(events):
    return sum(score>=COUNT_CONFIDENCE and target is None for score,target,_ in events)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows):
    import numpy as np

    strata=defaultdict(list)
    for row in rows:
        for key in (
            (row["class"], "all", "all", "all"),
            (row["class"], row["short_band"], "all", "all"),
            (row["class"], row["short_band"], row["video"], "all"),
            (row["class"], row["short_band"], "all", row["outcome"]),
        ):
            strata[key].append(row)
    result=[]
    for (label,band,video,outcome),items in sorted(strata.items()):
        counts=Counter(row["outcome"] for row in items)
        row={"class":label,"short_band":band,"video":video,"outcome":outcome,"labels":len(items)}
        row.update({key:counts[key] for key in OUTCOMES})
        for group in GROUPS:
            for key in (*STAGES, "IR_P3_minus_upsampled_P4"):
                cols=[sample[f"{group}_{key}"] for sample in items]
                valid=[x for x in cols if x is not None]
                row[f"{group}_{key}_median"]=round(float(np.median(valid)),5) if valid else None
                if key=="IR_P3_minus_upsampled_P4":
                    row[f"{group}_contrast_valid_n"]=len(valid)
        result.append(row)
    return result


def example_rows(rows, label, outcome):
    eligible=[row for row in rows if row["class"]==label and row["outcome"]==outcome]
    if not eligible:
        return []
    preferred=[row for row in eligible if row["short_band"]=="8-<16"] or eligible
    per_video=defaultdict(list)
    for row in preferred:
        per_video[row["video"]].append(row)
    selected=[]
    for video,items in sorted(per_video.items(),key=lambda item:(-len(item[1]),item[0]))[:2]:
        ordered=sorted(items,key=lambda item:(item["rgb"],item["target_index_in_image"]))
        selected.append(ordered[len(ordered)//2])
    return selected


def paint_examples(output, rows, images, data):
    import cv2
    import numpy as np

    out=output/"examples"
    out.mkdir()
    font=cv2.FONT_HERSHEY_SIMPLEX
    rgb_root=(Path(data["path"])/data["rgb_dir"]).resolve()
    ir_root=Path(data["path"])/data["thermal_dir"]
    files=[]
    for label in CLASSES:
        for outcome in OUTCOMES:
            for row in example_rows(rows,label,outcome):
                path=Path(row["rgb"])
                pair=ir_root/path.resolve().relative_to(rgb_root)
                rgb,ir=cv2.imread(str(path)),cv2.imread(str(pair))
                if rgb is None or ir is None:
                    raise RuntimeError(f"Cannot open the RGB/IR pair for {path}")
                if ir.shape[:2]!=IMAGE_SIZE:
                    ir=cv2.resize(ir,(640,480))
                box=[row[k] for k in ("x1","y1","x2","y2")]
                cx,cy=(box[0]+box[2])/2,(box[1]+box[3])/2
                half_w=max(58,(box[2]-box[0])*1.05)
                half_h=max(45,(box[3]-box[1])*1.05)
                left,top=max(0,int(cx-half_w)),max(0,int(cy-half_h))
                right,bottom=min(640,int(cx+half_w)),min(480,int(cy+half_h))
                tiles=[("RGB crop",rgb),("IR crop",ir)]
                blank=np.full_like(rgb,34)
                tiles.append(("GT outlined in green",blank))
                for group in GROUPS:
                    for stage in STAGES:
                        heat=images[row["rgb"]][group][stage]
                        heat=cv2.resize(heat,(640,480),interpolation=cv2.INTER_NEAREST)
                        tiles.append((f"{group} | {stage}",cv2.applyColorMap(heat,cv2.COLORMAP_INFERNO)))
                canvas=np.full((654,1050,3),(27,22,20),dtype=np.uint8)
                title=f"{path.stem} | {label} | {outcome} | label short edge {row['short_edge_px']:.1f} px"
                cv2.putText(canvas,title,(15,23),font,.63,(245,245,245),1,cv2.LINE_AA)
                for j,(tag,tile) in enumerate(tiles):
                    canvas_x,canvas_y=15+(j%3)*345,40+(j//3)*200
                    cv2.putText(canvas,tag,(canvas_x,canvas_y+13),font,.47,(230,230,230),1,cv2.LINE_AA)
                    panel=cv2.resize(tile[top:bottom,left:right],(330,170),interpolation=cv2.INTER_NEAREST)
                    if j!=2:
                        x1,x2=((int((box[k]-left)*330/(right-left))) for k in (0,2))
                        y1,y2=((int((box[k]-top)*170/(bottom-top))) for k in (1,3))
                        cv2.rectangle(panel,(x1,y1),(x2,y2),(100,255,140),2)
                    else:
                        for line,group in enumerate(GROUPS):
                            score=row[f"{group}_score_at_budget"]
                            val=row[f"{group}_iou_at_budget"]
                            text=f"{group}: " + (f"score {score:.3f}, IoU {val:.3f}" if score is not None else "miss at working point")
                            cv2.putText(panel,text,(10,60+line*32),font,.48,(240,240,240),1,cv2.LINE_AA)
                    canvas[canvas_y+18:canvas_y+188,canvas_x:canvas_x+330]=panel
                name=f"{label}_{outcome}_{path.stem}_{row['target_index_in_image']}.png"
                if not cv2.imwrite(str(out/name),canvas):
                    raise RuntimeError(f"Cannot save example {name}")
                files.append(str((out/name).relative_to(output)))
    return files


def run(archives, device, output, limit=None, gpu_uuid=None, shared_gpu=False):
    import torch
    from tools.ratio2_ab_diagnostics import write_json
    from ultralytics.models.yolo.detect.val import DetectionValidator

    data={**archives[GROUPS[0]].data,"cache_dir":str(output/"cache")}
    models={group:archive.model(device) for group,archive in archives.items()}
    for group,model in models.items():
        stages={"p2"} if group==GROUPS[0] else {"p2","p4"}
        if set(model.yaml["cross_layer_stages"])!=stages:
            raise RuntimeError(f"{group} does not match the declared layout")
        model.eval()
    validator=DetectionValidator(save_dir=output,args={
        "split":"val","imgsz":[480,640],"batch":1,"workers":0,"half":False,
        "conf":EVAL_CONF,"iou":EVAL_IOU,"max_det":MAX_DET,"rect":True,"plots":False,
    })
    validator.device=device
    validator.training=False
    validator.data=data
    validator.stride=32
    loader=validator.get_dataloader(data["val"],1)
    if len(loader.dataset)!=1200:
        raise RuntimeError("Expected all 1,200 image pairs in internal VAL")
    records=[]
    pictures={}
    events={group:{label:[] for label in CLASSES} for group in GROUPS}
    with ExitStack() as hooks, torch.inference_mode():
        captures={group:capture_p4_inputs(model,hooks) for group,model in models.items()}
        for step,batch in enumerate(loader,1):
            batch=validator.preprocess(batch)
            prepared=validator._prepare_batch(0,batch)
            if tuple(prepared["ori_shape"])!=IMAGE_SIZE or tuple(prepared["imgsz"])!=IMAGE_SIZE:
                raise RuntimeError("This probe requires the archived 640×480 native VAL geometry")
            if any(prepared["ratio_pad"][1]):
                raise RuntimeError("Unexpected letterbox padding. Review the annotation mapping.")
            truth=prepared["bbox"].cpu()
            classes=prepared["cls"].cpu()
            boxes=truth.tolist()
            masks=list(neighborhood_masks(boxes))
            file=str(Path(batch["im_file"][0]))
            video=Path(file).stem.split("_frame_")[0]
            indices=list(range(len(records),len(records)+len(truth)))
            for i,box in enumerate(boxes):
                short=min(box[2]-box[0],box[3]-box[1])
                records.append({
                    "rgb":file,"video":video,"target_index_in_image":i,"class":CLASSES[int(classes[i])],
                    "x1":box[0],"y1":box[1],"x2":box[2],"y2":box[3],
                    "short_edge_px":short,"short_band":short_band(short),
                })
            pictures[file]={}
            for group,model in models.items():
                capture=captures[group]
                capture.clear()
                raw=model(batch["img"])
                amp=response_maps(capture)
                adjusted=validator._prepare_pred(validator.postprocess(raw)[0],prepared).cpu()
                for label,score,target,iou in associate(adjusted,truth,classes,indices):
                    events[group][label].append((score,target,iou))
                for target,(foreground,background) in zip(indices,masks,strict=True):
                    scores={name:rank_contrast(response,foreground,background) for name,response in amp.items()}
                    for name,value in scores.items():
                        records[target][f"{group}_{name}"]=value
                    before,after=scores["IR_P4_upsampled"],scores["IR_P3_native"]
                    records[target][f"{group}_IR_P3_minus_upsampled_P4"] = (
                        after-before if before is not None and after is not None else None
                    )
                pictures[file][group]={key:picture_map(value) for key,value in amp.items()}
            if step%100==0:
                print(f"两个权重均完成 {step}/1200 对",flush=True)
            if limit is not None and step==limit:
                break
    if limit is None and (step!=1200 or Counter(r["class"] for r in records)!=Counter({"fire":1209,"person":633})):
        raise RuntimeError("VAL sample and ground-truth counts do not match the archive")
    fixed={group:{label:fixed_fp(items) for label,items in values.items()} for group,values in events.items()}
    budgets={label:min(fixed[group][label] for group in GROUPS) for label in CLASSES}
    report={"split":"internal_val","images":step,"minimum_budget_search_confidence":COUNT_CONFIDENCE,
            "nms_iou":EVAL_IOU,"matching_iou":MATCH_IOU,"fp_budgets":budgets,
            "fp_candidates_at_025":fixed,"working_points":{}}
    hits={}
    for group in GROUPS:
        report["working_points"][group]={}
        hits[group]={}
        for label in CLASSES:
            value,by_target=at_budget(events[group][label],budgets[label])
            report["working_points"][group][label]=value
            hits[group].update(by_target)
            low={target:(score,iou) for score,target,iou in events[group][label] if target is not None}
            for i,row in enumerate(records):
                if row["class"]!=label:continue
                full_score,full_iou=low.get(i,(None,None))
                score,iou=by_target.get(i,(None,None))
                row.update({f"{group}_score_at_budget":score,f"{group}_iou_at_budget":iou,
                            f"{group}_score_matched_at_001":full_score,f"{group}_iou_matched_at_001":full_iou})
    for i,row in enumerate(records):
        old,new=(i in hits[group] for group in GROUPS)
        row["outcome"]="both_hit" if old and new else "lost" if old else "recovered" if new else "both_miss"
    report["outcomes"]={label:dict(Counter(row["outcome"] for row in records if row["class"]==label)) for label in CLASSES}
    write_csv(output/"per_target.csv",records)
    write_csv(output/"strata.csv",aggregate(records))
    report["examples"]=paint_examples(output,records,pictures,data)
    write_json(output/"manifest.json",{
        "weights":{name:archive.manifest() for name,archive in archives.items()},
        "gpu_uuid":gpu_uuid,"shared_gpu":shared_gpu,"images":step,"images_requested":limit or 1200,
        "checkpoint_surgery":False,"feature_source":"before fusion",
        "feature_grids":{"RGB_P4":[40,30],"IR_P4_native":[20,15],"IR_P3_native":[40,30]},
        "local_contrast":"weighted probability that a target grid cell has higher channel RMS than a nearby background grid cell; 0.5 credit for ties",
        "display":"per-map p25 to p95 response range; normalized heatmaps are illustrative",
    })
    write_json(output/"summary.json",report)
    print(json.dumps({key:value for key,value in report.items() if key!="examples"},ensure_ascii=False,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu",type=int,choices=range(4),help="Physical GPU index; omit for 2-thread CPU")
    parser.add_argument("--allow-shared-gpu",action="store_true",help="Explicitly permit an occupied GPU selected by --gpu")
    parser.add_argument("--check",action="store_true",help="Check the full path with 8 internal VAL image pairs on CPU")
    args=parser.parse_args()
    if args.allow_shared_gpu and args.gpu is None:
        parser.error("--allow-shared-gpu requires --gpu")
    if args.check and args.gpu is not None:
        parser.error("--check runs on CPU")
    gpu_uuid=None
    if args.gpu is not None:
        gpu_uuid=subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    configure_cuda_visibility(gpu_uuid,args.allow_shared_gpu,cpu=gpu_uuid is None)
    import torch

    torch.set_num_threads(2)
    if gpu_uuid:
        check_cuda_visibility(gpu_uuid,torch.cuda.device_count())
    device=torch.device("cuda:0" if gpu_uuid else "cpu")
    archives=load_archives()
    if args.check:
        with TemporaryDirectory(prefix="p4_probe_smoke_") as work:
            run(archives,device,Path(work),limit=8)
            print("Check passed: captured maps, matched budgets, rendered examples and wrote both tables.")
    else:
        output=Path(mkdtemp(prefix="eval_val_",dir=Path(__file__).resolve().parent))
        print(f"结果目录：{output}",flush=True)
        run(archives,device,output,gpu_uuid=gpu_uuid,shared_gpu=args.allow_shared_gpu)
        print(f"分析完成：{output/'summary.json'}",flush=True)


if __name__=="__main__":
    main()

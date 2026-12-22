"""Trace pre-filter and post-filter fire boxes for the VAL common misses."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory, mkdtemp

from run import GROUPS, IMAGE_SIZE, MATCH_IOU, associate, load_archives
from tools.ratio2_complement_runtime import check_cuda_visibility, configure_cuda_visibility

BASE = Path(__file__).resolve().parent
SOURCE = BASE / "eval_val_2ew5otap"


def load_targets(check):
    summary = json.loads((SOURCE / "summary.json").read_text())
    cutoffs = {group: summary["working_points"][group]["fire"]["confidence"] for group in GROUPS}
    frames = defaultdict(list)
    with (SOURCE / "per_target.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if (row["class"], row["short_band"], row["outcome"]) == ("fire", "8-<16", "both_miss"):
                frames[row["rgb"]].append(row)
    if len(frames) != 91 or sum(map(len, frames.values())) != 118:
        raise RuntimeError("Expected the recorded 118 misses on 91 VAL frames")
    if check:
        first_per_video = {}
        for image, rows in sorted(frames.items()):
            first_per_video.setdefault(rows[0]["video"], (image, rows))
        frames = dict(first_per_video.values())
    return frames, cutoffs


def trace_boxes(raw, prepared, validator):
    import torch
    from ultralytics.utils.ops import scale_boxes, xywh2xyxy

    decoded = raw[0] if isinstance(raw, (list, tuple)) else raw
    if decoded.ndim != 3 or decoded.shape[:2] != (1, 6):
        raise RuntimeError(f"Expected unfilted YOLO output as [1, 6, anchors], got {decoded.shape}")
    boxes = xywh2xyxy(decoded[0, :4].T)
    boxes = scale_boxes(prepared["imgsz"], boxes, prepared["ori_shape"], ratio_pad=prepared["ratio_pad"])
    if not torch.isfinite(boxes).all() or not torch.isfinite(decoded[0, 4:]).all():
        raise RuntimeError("Non-finite raw detections")
    fire_scores = decoded[0, 4]
    after = validator._prepare_pred(validator.postprocess(raw)[0], prepared).cpu()
    return boxes.cpu(), fire_scores.cpu(), after


def trace_target(boxes, scores, after, gt, cutoff, matched_at_budget):
    from ultralytics.utils.metrics import box_iou

    raw_iou = box_iou(boxes, gt.unsqueeze(0)).flatten()
    after_fire = after[after[:, 5] == 0]
    post_iou = box_iou(after_fire[:, :4], gt.unsqueeze(0)).flatten()
    qualified = raw_iou >= MATCH_IOU
    post_qualified = post_iou >= MATCH_IOU
    best_raw_score = float(scores[qualified].max()) if qualified.any() else None
    best_post_score = float(after_fire[post_qualified, 4].max()) if post_qualified.any() else None
    if matched_at_budget:
        reason = "replay_matched_at_budget"
    elif best_raw_score is None:
        reason = "no_raw_box_iou_ge_050"
    elif best_raw_score < cutoff:
        reason = "raw_box_but_low_fire_score"
    elif best_post_score is None or best_post_score < cutoff:
        reason = "raw_candidate_absent_after_filtering"
    else:
        reason = "post_candidate_present_but_unmatched"
    return {
        "reason": reason,
        "raw_max_iou": float(raw_iou.max()),
        "raw_boxes_iou_ge_050": int(qualified.sum()),
        "raw_best_fire_score_with_iou_ge_050": best_raw_score,
        "post_best_fire_score_with_iou_ge_050": best_post_score,
    }


def run(output, frames, cutoffs, gpu_uuid=None, shared_gpu=False):
    import torch
    from tools.ratio2_ab_diagnostics import write_json
    from tools.ratio2_complement_runtime import EVAL_CONF, EVAL_IOU, MAX_DET
    from ultralytics.models.yolo.detect.val import DetectionValidator

    torch.set_num_threads(2)
    if gpu_uuid:
        check_cuda_visibility(gpu_uuid, torch.cuda.device_count())
    device = torch.device("cuda:0" if gpu_uuid else "cpu")
    archives = load_archives()
    models = {group: archive.model(device).eval() for group, archive in archives.items()}
    data = dict(archives[GROUPS[0]].data)
    rgb_root = (Path(data["path"]) / data["rgb_dir"]).resolve()
    expected = {Path(key).resolve().relative_to(rgb_root).with_suffix("").as_posix() for key in frames}
    archived = Path(data["val"]).read_text(encoding="utf-8").splitlines()
    selected = [line for line in archived if line.strip() in expected]
    if len(selected) != len(expected):
        raise RuntimeError("Some targets were not in the recorded VAL list")
    subset = output / "val_targets.txt"
    subset.write_text("\n".join(selected) + "\n", encoding="utf-8")
    data.update(val=str(subset), cache_dir=str(output / "cache"))
    validator = DetectionValidator(save_dir=output, args={
        "split":"val", "imgsz":[480,640], "batch":1, "workers":0, "half":False,
        "conf":EVAL_CONF, "iou":EVAL_IOU, "max_det":MAX_DET, "rect":True, "plots":False,
    })
    validator.device, validator.training, validator.data, validator.stride = device, False, data, 32
    loader = validator.get_dataloader(str(subset),1)
    if len(loader.dataset) != len(frames):
        raise RuntimeError("A frame was lost in the RGB/IR loader")

    result = []
    with torch.inference_mode():
        for step,batch in enumerate(loader,1):
            batch=validator.preprocess(batch)
            prepared=validator._prepare_batch(0,batch)
            if tuple(prepared["ori_shape"]) != IMAGE_SIZE:
                raise RuntimeError("Unexpected original RGB size")
            image=batch["im_file"][0]
            truth=prepared["bbox"].cpu()
            labels=prepared["cls"].cpu()
            targets=frames[image]
            rows=[]
            indices=[]
            for target in targets:
                index=int(target["target_index_in_image"])
                saved=torch.tensor([float(target[k]) for k in ("x1","y1","x2","y2")])
                if int(labels[index]) != 0:
                    raise RuntimeError("A saved fire target changed class or order")
                torch.testing.assert_close(truth[index],saved,atol=0.002,rtol=0)
                indices.append(index)
                rows.append({"rgb":image,"video":target["video"],"target_index":index,
                             "short_edge_px":target["short_edge_px"],"IR_P3_contrast":target["P2P4_cross_IR_P3_native"],
                             "RGB_P4_contrast":target["P2P4_cross_RGB_P4"]})
            for group,model in models.items():
                boxes,scores,after=trace_boxes(model(batch["img"]),prepared,validator)
                cutoff=cutoffs[group]
                matched={target for label,conf,target,_ in associate(after,truth,labels,list(range(len(truth))))
                         if label=="fire" and target is not None and conf>=cutoff}
                for index,row in zip(indices,rows,strict=True):
                    observations=trace_target(boxes,scores,after,truth[index],cutoff,index in matched)
                    row.update({f"{group}_{key}":value for key,value in observations.items()})
            result.extend(rows)
            if step % 15 == 0 or step == len(frames):
                print(f"完成 {step}/{len(frames)} 帧",flush=True)
    if len(result)!=sum(map(len,frames.values())):
        raise RuntimeError("Did not trace all selected targets")
    with (output/"per_target_trace.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    summary={
        "source":str(SOURCE),"split":"internal_val","frames":len(frames),"targets":len(result),
        "gpu_uuid":gpu_uuid,"shared_gpu":shared_gpu,
        "matching_iou":MATCH_IOU,"frozen_group_thresholds":cutoffs,
        "checkpoint_sha256":{group:archives[group].manifest()["weights_sha256"] for group in GROUPS},
        "by_group":{group:dict(Counter(row[f"{group}_reason"] for row in result)) for group in GROUPS},
        "by_video":{video:{group:dict(Counter(row[f"{group}_reason"] for row in result if row["video"]==video))
                           for group in GROUPS} for video in sorted({row["video"] for row in result})},
        "paired_reason_transitions":[{"P2_only":a,"P2_P4":b,"targets":n} for (a,b),n in
            Counter((row[f"{GROUPS[0]}_reason"],row[f"{GROUPS[1]}_reason"]) for row in result).most_common()],
    }
    write_json(output/"trace_summary.json",summary)
    print(json.dumps(summary["by_group"],ensure_ascii=False,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, choices=range(4), help="Select a physical GPU by index")
    parser.add_argument("--allow-shared-gpu", action="store_true", help="Permit sharing the selected GPU")
    parser.add_argument("--check",action="store_true",help="Validate on one recorded frame per video")
    args=parser.parse_args()
    if args.allow_shared_gpu and args.gpu is None:
        parser.error("--allow-shared-gpu requires --gpu")
    if args.check and args.gpu is not None:
        parser.error("--check runs on CPU")
    gpu_uuid = None
    if args.gpu is not None:
        gpu_uuid = subprocess.check_output(
            ["nvidia-smi", "-i", str(args.gpu), "--query-gpu=uuid", "--format=csv,noheader"],
            text=True,
        ).strip()
    configure_cuda_visibility(gpu_uuid, args.allow_shared_gpu, cpu=gpu_uuid is None)
    frames,cutoffs=load_targets(args.check)
    if args.check:
        with TemporaryDirectory(prefix="p4_trace_check_") as temp:
            run(Path(temp),frames,cutoffs)
        return
    output=Path(mkdtemp(prefix="trace_both_miss_",dir=BASE))
    print(f"诊断目录：{output}",flush=True)
    run(output,frames,cutoffs,gpu_uuid=gpu_uuid,shared_gpu=args.allow_shared_gpu)
    print(f"完成：{output/'trace_summary.json'}",flush=True)


if __name__ == "__main__":
    main()

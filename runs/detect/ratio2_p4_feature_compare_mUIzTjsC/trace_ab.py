"""Trace matched-budget fire detections in the Protocol A P3 comparison."""

import argparse
from collections import Counter, defaultdict
from itertools import groupby
import csv
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory, mkdtemp

from run import IMAGE_SIZE, MATCH_IOU, ROOT, associate
from tools.ratio2_complement_runtime import check_cuda_visibility, configure_cuda_visibility

BASE = Path(__file__).resolve().parent
REFERENCE = ROOT / "runs/detect/ratio2_ab_20261203_170823_4ydl4l5b"
GROUPS = ("A", "B")
EXPERIMENTS = {"A":"ratio2_concat", "B":"ratio2_cross_layer_concat"}
COUNT_CONF = 0.25


def load_archives():
    from tools.ratio2_ab_diagnostics import load_data
    from tools.run_ratio2_complements import ArchivedDetector
    from tools.run_ratio2_extensions import sha256, verify_data_contract

    all_weights = json.loads(
        (ROOT / "runs/detect/protocol_a_test38_ki078tab/run_manifest.json").read_text()
    )["weights"]
    archives = {}
    for group in GROUPS:
        run = REFERENCE / group
        weights = (run / "weights/best.pt").resolve(strict=True)
        training = json.loads((run / "experiment_manifest.json").read_text())
        if training["experiment"] != EXPERIMENTS[group] or sha256(weights) != all_weights[group]["sha256"]:
            raise RuntimeError(f"Unexpected archive for {group}")
        config = Path(training["data_config"])
        data = load_data(config, Path(training["data_root"]).resolve(strict=True))
        verify_data_contract(data, training["resolved_data"])
        hashes = {key:sha256(data[key]) for key in ("train","val")}
        for key,digest in hashes.items():
            if digest != sha256(ROOT / "splits/rgbt3m_protocol_a" / f"{key}.txt"):
                raise RuntimeError(f"Archived {key} list differs from Protocol A")
        archives[group] = ArchivedDetector(config,data,weights,hashes)
    archives["A"].compatible_with(archives["B"])
    return archives


def load_targets(check, target_mode):
    import torch
    from ultralytics.utils.metrics import box_iou

    scores = {}
    all_targets = {}
    cutoffs = {}
    expected_fps = {}
    hits = {}
    for group in GROUPS:
        folder = REFERENCE / group / "internal_val"
        metrics = json.loads((folder / "internal_val_metrics.json").read_text())
        expected_fps[group] = metrics["fire_false_positive_candidates"]
        events = []
        observed = {}
        with (folder / "fire_errors.jsonl").open(encoding="utf-8") as file:
            for row in map(json.loads,file):
                frame = row["rgb"]
                truth = [tuple(b) for b in row["fire_labels"]]
                pred = row["fire_predictions_at_threshold"]
                observed.update({(frame,b):min(b[2]-b[0],b[3]-b[1]) for b in truth})
                if not truth:
                    events.extend((b[4],None) for b in pred)
                    continue
                if not pred:
                    continue
                overlaps = box_iou(torch.tensor(pred)[:,:4],torch.tensor(truth))
                for index in torch.tensor(pred)[:,4].argsort(descending=True).tolist():
                    iou,j = overlaps[index].max(dim=0)
                    if iou >= MATCH_IOU:
                        events.append((pred[index][4],(frame,truth[int(j)])))
                        overlaps[:,j] = -1
                    else:
                        events.append((pred[index][4],None))
        if sum(key is None for _,key in events) != expected_fps[group]:
            raise RuntimeError(f"Archived fire counts could not be reproduced for {group}")
        if all_targets and observed != all_targets:
            raise RuntimeError("A and B record different targets")
        all_targets = observed
        scores[group] = events

    budget = min(expected_fps.values())
    points = {}
    for group in GROUPS:
        fp = 0
        hits[group] = set()
        cutoffs[group] = COUNT_CONF
        for confidence,tied in groupby(sorted(scores[group],key=lambda x:x[0],reverse=True),key=lambda x:x[0]):
            block = list(tied)
            increment = sum(key is None for _,key in block)
            if fp+increment > budget:
                break
            fp += increment
            cutoffs[group] = confidence
            hits[group].update(key for _,key in block if key is not None)
        points[group] = {"cutoff":cutoffs[group],"fp":fp,"matched_fire":len(hits[group])}

    outcomes = {
        "common": {"both_miss"},
        "changed": {"recovered", "lost"},
        "all": {"both_hit", "both_miss", "recovered", "lost"},
    }
    labels = {
        (False, False): "both_miss",
        (False, True): "recovered",
        (True, False): "lost",
        (True, True): "both_hit",
    }
    frames = defaultdict(list)
    for (frame, box), short_edge in sorted(all_targets.items()):
        if not 8 <= round(short_edge, 3) < 16:
            continue
        outcome = labels[(frame, box) in hits["A"], (frame, box) in hits["B"]]
        if outcome in outcomes[target_mode]:
            frames[frame].append({
                "box": box, "short_edge_px": short_edge,
                "video": Path(frame).stem.split("_frame_")[0], "archived_outcome": outcome,
            })
    print("Frozen A/B fire working points:", json.dumps(points), flush=True)
    counts = Counter(row["archived_outcome"] for rows in frames.values() for row in rows)
    print(f"Short edge [8, 16) px, {len(frames)} images:", json.dumps(counts), flush=True)
    if not frames:
        raise RuntimeError(f"No eligible {target_mode} targets")
    if check:
        first_per_stratum = {}
        for frame, rows in frames.items():
            for row in rows:
                stratum = (row["video"], row["archived_outcome"])
                first_per_stratum.setdefault(stratum, frame)
        frames = {frame:frames[frame] for frame in dict.fromkeys(first_per_stratum.values())}
    return frames,cutoffs

def trace_boxes(raw, prepared, validator, class_id=0):
    import torch
    from ultralytics.utils.ops import scale_boxes, xywh2xyxy

    decoded = raw[0] if isinstance(raw, (list, tuple)) else raw
    if decoded.ndim != 3 or decoded.shape[:2] != (1, 6):
        raise RuntimeError(f"Expected unfiltered YOLO output as [1, 6, anchors], got {decoded.shape}")
    boxes = xywh2xyxy(decoded[0, :4].T)
    boxes = scale_boxes(prepared["imgsz"], boxes, prepared["ori_shape"], ratio_pad=prepared["ratio_pad"])
    if not torch.isfinite(boxes).all() or not torch.isfinite(decoded[0, 4:]).all():
        raise RuntimeError("Non-finite raw detections")
    class_scores = decoded[0, 4:] if class_id is None else decoded[0, 4 + class_id]
    after = validator._prepare_pred(validator.postprocess(raw)[0], prepared).cpu()
    return boxes.cpu(), class_scores.cpu(), after


def trace_target(boxes, scores, after, gt, cutoff, matched_at_budget, class_id=0):
    from ultralytics.utils.metrics import box_iou

    raw_iou = box_iou(boxes, gt.unsqueeze(0)).flatten()
    label = ("fire", "person")[class_id]
    after_class = after[after[:, 5] == class_id]
    post_iou = box_iou(after_class[:, :4], gt.unsqueeze(0)).flatten()
    qualified = raw_iou >= MATCH_IOU
    post_qualified = post_iou >= MATCH_IOU
    best_raw_score = float(scores[qualified].max()) if qualified.any() else None
    best_post_score = float(after_class[post_qualified, 4].max()) if post_qualified.any() else None
    if matched_at_budget:
        reason = "replay_matched_at_budget"
    elif best_raw_score is None:
        reason = "no_raw_box_iou_ge_050"
    elif best_raw_score < cutoff:
        reason = f"raw_box_but_low_{label}_score"
    elif best_post_score is None or best_post_score < cutoff:
        reason = "raw_candidate_absent_after_filtering"
    else:
        reason = "post_candidate_present_but_unmatched"
    return {
        "reason": reason,
        "raw_max_iou": float(raw_iou.max()),
        "raw_boxes_iou_ge_050": int(qualified.sum()),
        f"raw_best_{label}_score_with_iou_ge_050": best_raw_score,
        f"post_best_{label}_score_with_iou_ge_050": best_post_score,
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
                saved=torch.tensor(target["box"])
                matches=((truth-saved).abs().amax(dim=1)<=0.002) & (labels==0)
                if int(matches.sum())!=1:
                    raise RuntimeError("A saved fire target could not be uniquely matched")
                index=int(matches.nonzero(as_tuple=True)[0][0])
                indices.append(index)
                rows.append({"rgb":image,"video":target["video"],"target_index":index,
                             "short_edge_px":target["short_edge_px"],
                             "archived_outcome":target["archived_outcome"]})
            for group,model in models.items():
                boxes,scores,after=trace_boxes(model(batch["img"]),prepared,validator)
                cutoff=cutoffs[group]
                matched = {
                    target: (confidence, iou)
                    for label, confidence, target, iou in associate(after, truth, labels, list(range(len(truth))))
                    if label == "fire" and target is not None and confidence >= cutoff
                }
                for index,row in zip(indices,rows,strict=True):
                    observations = trace_target(boxes, scores, after, truth[index], cutoff, index in matched)
                    observations["matched_score"], observations["matched_iou"] = matched.get(index, (None, None))
                    row.update({f"{group}_{key}": value for key, value in observations.items()})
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
        "source":str(REFERENCE),"split":"internal_val","frames":len(frames),"targets":len(result),
        "gpu_uuid":gpu_uuid,"shared_gpu":shared_gpu,
        "matching_iou":MATCH_IOU,"frozen_group_thresholds":cutoffs,
        "checkpoint_sha256":{group:archives[group].manifest()["weights_sha256"] for group in GROUPS},
        "by_group":{group:dict(Counter(row[f"{group}_reason"] for row in result)) for group in GROUPS},
        "by_video":{video:{group:dict(Counter(row[f"{group}_reason"] for row in result if row["video"]==video))
                           for group in GROUPS} for video in sorted({row["video"] for row in result})},
        "paired_reason_transitions":[{"A":a,"B":b,"targets":n} for (a,b),n in
            Counter((row[f"{GROUPS[0]}_reason"],row[f"{GROUPS[1]}_reason"]) for row in result).most_common()],
    }
    for outcome, detected, missed in (("recovered", "B", "A"), ("lost", "A", "B")):
        archived = [row for row in result if row["archived_outcome"] == outcome]
        if not archived:
            continue
        reproduced = [
            row for row in archived
            if row[f"{detected}_matched_score"] is not None and row[f"{missed}_matched_score"] is None
        ]
        summary.setdefault("by_outcome", {})[outcome] = {
            "archived_targets": len(archived),
            "reproduced_targets": len(reproduced),
            "replay_disagreements": len(archived) - len(reproduced),
            "archived_targets_by_video": dict(Counter(row["video"] for row in archived)),
            "missed_group": missed,
            "miss_reasons": dict(Counter(row[f"{missed}_reason"] for row in reproduced)),
            "fire_score_comparison_when_both_have_qualified_raw_boxes": dict(Counter(
                "higher_on_detected_side"
                if row[f"{detected}_raw_best_fire_score_with_iou_ge_050"]
                > row[f"{missed}_raw_best_fire_score_with_iou_ge_050"]
                else "same_or_lower_on_detected_side"
                for row in reproduced
                if row[f"{missed}_raw_best_fire_score_with_iou_ge_050"] is not None
                and row[f"{detected}_raw_best_fire_score_with_iou_ge_050"] is not None
            )),
        }
    write_json(output/"trace_summary.json",summary)
    print(json.dumps(summary.get("by_outcome", summary["by_group"]),ensure_ascii=False,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, choices=range(4), help="Select a physical GPU by index")
    parser.add_argument("--allow-shared-gpu", action="store_true", help="Permit sharing the selected GPU")
    parser.add_argument("--targets", choices=("common", "changed"), default="common",
                        help="Trace common misses or targets recovered/lost by B")
    parser.add_argument("--check", action="store_true", help="Validate on one frame per video and outcome")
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
    frames,cutoffs=load_targets(args.check, args.targets)
    if args.check:
        with TemporaryDirectory(prefix="ab_trace_check_") as temp:
            run(Path(temp),frames,cutoffs)
        return
    prefix = "trace_ab_changed_" if args.targets == "changed" else "trace_ab_both_miss_"
    output = Path(mkdtemp(prefix=prefix, dir=BASE))
    print(f"诊断目录：{output}",flush=True)
    run(output,frames,cutoffs,gpu_uuid=gpu_uuid,shared_gpu=args.allow_shared_gpu)
    print(f"完成：{output/'trace_summary.json'}",flush=True)


if __name__ == "__main__":
    main()

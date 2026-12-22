"""Compare person detections from A and B on archived Protocol A VAL."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory, mkdtemp

from probe_p3_ir_detail import validation_subset
from run import at_budget, fixed_fp, short_band
from trace_ab import BASE, COUNT_CONF, GROUPS, IMAGE_SIZE, MATCH_IOU, associate, load_archives, trace_boxes
from tools.ratio2_complement_runtime import check_cuda_visibility, configure_cuda_visibility

PERSON = 1
PERSON_EXAMPLES = BASE / "eval_val_2ew5otap" / "per_target.csv"


def smoke_frames():
    frames = {}
    counts = Counter()
    with PERSON_EXAMPLES.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["class"] != "person" or row["rgb"] in frames or counts[row["video"]] >= 2:
                continue
            frames[row["rgb"]] = None
            counts[row["video"]] += 1
    return frames


def measure_people(boxes, scores, after, truth):
    from ultralytics.utils.metrics import box_iou

    raw_iou = box_iou(boxes, truth)
    post = after[after[:, 5] == PERSON]
    post_iou = box_iou(post[:, :4], truth)
    for raw_column, post_column in zip(raw_iou.T, post_iou.T, strict=True):
        raw_ok, post_ok = raw_column >= MATCH_IOU, post_column >= MATCH_IOU
        yield {
            "raw_max_iou": float(raw_column.max()),
            "raw_qualified_score": float(scores[raw_ok].max()) if raw_ok.any() else None,
            "post_qualified_score": float(post[post_ok, 4].max()) if post_ok.any() else None,
        }


def miss_reason(row, group, threshold):
    raw_score = row[f"{group}_raw_qualified_score"]
    post_score = row[f"{group}_post_qualified_score"]
    if row[f"{group}_matched_score"] is not None:
        return "matched_at_budget"
    if raw_score is None:
        return "no_raw_box_iou_ge_050"
    if raw_score < threshold:
        return "raw_box_but_low_person_score"
    if post_score is None or post_score < threshold:
        return "raw_candidate_absent_after_filtering"
    return "post_candidate_present_but_unmatched"


def summarize(rows):
    def delta(metric):
        pairs = [row[f"B_{metric}"] - row[f"A_{metric}"] for row in rows
                 if row[f"B_{metric}"] is not None and row[f"A_{metric}"] is not None]
        return {"pairs": len(pairs), "median_B_minus_A": median(pairs) if pairs else None,
                "B_higher": sum(change > 0 for change in pairs)}

    return {
        "targets": len(rows),
        "outcomes": dict(Counter(row["outcome"] for row in rows)),
        "A_reasons_in_B_recoveries": dict(Counter(row["A_reason"] for row in rows if row["outcome"] == "recovered")),
        "B_reasons_in_B_losses": dict(Counter(row["B_reason"] for row in rows if row["outcome"] == "lost")),
        "raw_qualified_person_score": delta("raw_qualified_score"),
        "raw_max_iou": delta("raw_max_iou"),
    }


def run(output, uuid, check):
    import torch

    torch.set_num_threads(2)
    if uuid:
        check_cuda_visibility(uuid, torch.cuda.device_count())
    device = torch.device("cuda:0" if uuid else "cpu")
    archives = load_archives()
    models = {group: archive.model(device).eval() for group, archive in archives.items()}
    selected = smoke_frames() if check else None
    validator, loader = validation_subset(archives["A"], selected, device, output)
    if len(loader.dataset) != (len(selected) if check else 1200):
        raise RuntimeError("Unexpected number of VAL pairs")

    events = {group: [] for group in GROUPS}
    people = {}
    with torch.inference_mode():
        for step, batch in enumerate(loader, 1):
            batch = validator.preprocess(batch)
            prepared = validator._prepare_batch(0, batch)
            if tuple(prepared["ori_shape"]) != IMAGE_SIZE or tuple(prepared["imgsz"]) != IMAGE_SIZE:
                raise RuntimeError("Unexpected archived VAL geometry")
            image = batch["im_file"][0]
            video = Path(image).stem.split("_frame_")[0]
            truth, labels = prepared["bbox"].cpu(), prepared["cls"].cpu()
            indices = (labels == PERSON).nonzero(as_tuple=True)[0].tolist()
            for index in indices:
                x1, y1, x2, y2 = truth[index].tolist()
                short = min(x2-x1, y2-y1)
                people[(image,index)] = {
                    "rgb": image, "video": video, "target_index": index, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "short_edge_px": short, "short_band": short_band(short),
                    "short_edge_same_ir_p3_cells": short/16, "short_edge_native_ir_p2_cells": short/8,
                }

            for group, model in models.items():
                boxes, scores, after = trace_boxes(model(batch["img"]), prepared, validator, class_id=PERSON)
                events[group].extend(
                    (score, (image, index) if index is not None else None, iou)
                    for label, score, index, iou in associate(after, truth, labels, range(len(truth)))
                    if label == "person"
                )
                for index, fields in zip(indices, measure_people(boxes, scores, after, truth[indices]), strict=True):
                    people[(image,index)].update({f"{group}_{key}": value for key,value in fields.items()})

            if step % 100 == 0 or step == len(loader.dataset):
                print(f"Processed {step}/{len(loader.dataset)} VAL pairs", flush=True)

    if not people or (not check and len(people) != 633):
        raise RuntimeError(f"Unexpected person annotation count: {len(people)}")
    fp_at_025 = {group: fixed_fp(events[group]) for group in GROUPS}
    budget = min(fp_at_025.values())
    points, hits = {}, {}
    for group in GROUPS:
        points[group], hits[group] = at_budget(events[group], budget)

    labels = {
        (True, True): "both_hit", (False, False): "both_miss",
        (False, True): "recovered", (True, False): "lost",
    }
    by_video_and_band = defaultdict(list)
    by_band = defaultdict(list)
    by_outcome = defaultdict(list)
    for key, row in people.items():
        for group in GROUPS:
            row[f"{group}_matched_score"], row[f"{group}_matched_iou"] = hits[group].get(key, (None, None))
            row[f"{group}_reason"] = miss_reason(row, group, points[group]["confidence"])
        row["outcome"] = labels[key in hits["A"], key in hits["B"]]
        by_outcome[row["outcome"]].append(row)
        by_band[row["short_band"]].append(row)
        by_video_and_band[(row["video"], row["short_band"])].append(row)

    with (output/"per_person.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(next(iter(people.values()))))
        writer.writeheader()
        writer.writerows(people.values())
    summary = {
        "split": "internal_val", "class": "person", "frames": len(loader.dataset), "matching_iou": MATCH_IOU,
        "budget_reference_confidence": COUNT_CONF, "person_fp_at_reference_confidence": fp_at_025,
        "person_fp_budget": budget, "working_points": points,
        "weights_sha256": {group: archives[group].manifest()["weights_sha256"] for group in GROUPS},
        "all_persons": summarize(people.values()),
        "by_outcome": {key: summarize(rows) for key,rows in sorted(by_outcome.items())},
        "by_short_band": {key: summarize(rows) for key,rows in sorted(by_band.items())},
        "by_video_and_short_band": [
            {"video": video, "short_band": band, **summarize(rows)}
            for (video,band),rows in sorted(by_video_and_band.items())
        ],
    }
    (output/"summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key:summary[key] for key in ("person_fp_budget", "working_points", "all_persons")},
                     indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, choices=range(4), help="Physical GPU index")
    parser.add_argument("--allow-shared-gpu", action="store_true")
    parser.add_argument("--check", action="store_true", help="CPU smoke test on a small VAL subset")
    args = parser.parse_args()
    if args.allow_shared_gpu and args.gpu is None:
        parser.error("--allow-shared-gpu requires --gpu")
    if args.check and args.gpu is not None:
        parser.error("--check runs on CPU")
    uuid = subprocess.check_output(
        ["nvidia-smi", "-i", str(args.gpu), "--query-gpu=uuid", "--format=csv,noheader"], text=True,
    ).strip() if args.gpu is not None else None
    configure_cuda_visibility(uuid, args.allow_shared_gpu, cpu=uuid is None)
    if args.check:
        with TemporaryDirectory(prefix="p3_person_ab_check_") as temp:
            run(Path(temp), uuid, check=True)
        return
    output = Path(mkdtemp(prefix="p3_person_ab_", dir=BASE))
    print(f"Output directory: {output}", flush=True)
    run(output, uuid, check=False)
    print(f"Completed: {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()

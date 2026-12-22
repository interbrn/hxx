"""Replay A/B raw boxes for changed short-edge targets on official TEST."""
import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory, mkdtemp

from compare_ab_coco_predictions import CATEGORIES, paired_delta
from probe_p3_ir_detail import validation_subset
from trace_ab import GROUPS, IMAGE_SIZE, associate, load_archives, trace_boxes, trace_target
from tools.ratio2_complement_runtime import check_cuda_visibility, configure_cuda_visibility


def select_targets(test_dir, check):
    expected = json.loads((test_dir / "short_edge_8to16/summary.json").read_text())
    frames = defaultdict(list)
    with (test_dir / "short_edge_8to16/per_target.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["outcome"] in {"recovered", "lost"}:
                frames[row["rgb"]].append(row)
    if not frames:
        raise RuntimeError("No changed targets to replay")
    if check:
        representatives = {}
        for image, rows in frames.items():
            for row in rows:
                representatives.setdefault((row["class"], row["outcome"], row["video"]), image)
        frames = {image:frames[image] for image in dict.fromkeys(representatives.values())}
    cutoffs = {category: {group: report["working_points_all_sizes"][group]["confidence"] for group in GROUPS}
               for category,report in expected["classes"].items()}
    return frames, cutoffs


def run(evaluation, output, uuid, check):
    import torch
    from tools.run_ratio2_extensions import sha256

    torch.set_num_threads(2)
    if uuid:
        check_cuda_visibility(uuid, torch.cuda.device_count())
    device = torch.device("cuda:0" if uuid else "cpu")
    manifest = json.loads((evaluation / "manifest.json").read_text())
    if manifest["evaluator"] != "COCOeval" or manifest["smoke_test"]:
        raise RuntimeError("Expected a completed full COCOeval archive")
    test_path = manifest["splits"]["official_test"]["path"]
    if sha256(test_path) != manifest["splits"]["official_test"]["sha256"]:
        raise RuntimeError("Archived TEST list has changed")
    archives = load_archives()
    if any(archive.manifest()["weights_sha256"] != manifest["weights"][group]["weights_sha256"]
           for group,archive in archives.items()):
        raise RuntimeError("A/B weights differ from the scored predictions")

    frames, cutoffs = select_targets(evaluation / "official_test", check)
    test_archive = replace(archives["A"], data={**archives["A"].data, "val": test_path})
    validator, loader = validation_subset(test_archive, frames, device, output)
    models = {group: archive.model(device).eval() for group,archive in archives.items()}
    result = []
    with torch.inference_mode():
        for step, batch in enumerate(loader, 1):
            batch = validator.preprocess(batch)
            prepared = validator._prepare_batch(0, batch)
            if tuple(prepared["ori_shape"]) != IMAGE_SIZE or tuple(prepared["imgsz"]) != IMAGE_SIZE:
                raise RuntimeError("Unexpected TEST geometry")
            image = batch["im_file"][0]
            rows = frames[image]
            truth, labels = prepared["bbox"].cpu(), prepared["cls"].cpu()
            for group, model in models.items():
                boxes, scores, after = trace_boxes(model(batch["img"]), prepared, validator, class_id=None)
                matched = {
                    index: (confidence, iou) for label,confidence,index,iou
                    in associate(after, truth, labels, range(len(truth)))
                    if index is not None and confidence >= cutoffs[label][group]
                }
                for row in rows:
                    index = int(row["target_index"])
                    class_id = CATEGORIES.index(row["class"])
                    expected_box = torch.tensor([float(row[key]) for key in ("x1","y1","x2","y2")])
                    if int(labels[index]) != class_id or float((truth[index]-expected_box).abs().max()) > .002:
                        raise RuntimeError("TEST label order differs from the COCO archive")
                    values = trace_target(boxes, scores[class_id], after, truth[index],
                                          cutoffs[row["class"]][group], index in matched, class_id=class_id)
                    row[f"{group}_raw_best_qualified_score"] = values[
                        f'raw_best_{row["class"]}_score_with_iou_ge_050']
                    row[f"{group}_raw_max_iou"] = values["raw_max_iou"]
                    row[f"{group}_raw_reason"] = values["reason"]
                    row[f"{group}_replay_matched"] = index in matched
            result.extend(rows)
            if step % 15 == 0 or step == len(frames):
                print(f"Official TEST raw replay: {step}/{len(frames)} frames", flush=True)

    if len(result) != sum(map(len, frames.values())):
        raise RuntimeError("Some TEST targets were not replayed")
    with (output / "per_target_raw.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    summary = {"split": "official_test", "frames": len(frames), "targets": len(result),
               "source": str(evaluation), "frozen_thresholds": cutoffs, "classes": {}}
    for category in CATEGORIES:
        outcomes = {}
        for outcome, detected, missed in (("recovered", "B", "A"), ("lost", "A", "B")):
            rows = [row for row in result if row["class"] == category and row["outcome"] == outcome]
            agreed = [row for row in rows if row[f"{detected}_replay_matched"] and not row[f"{missed}_replay_matched"]]
            outcomes[outcome] = {
                "targets": len(rows), "replay_disagreements": len(rows)-len(agreed),
                "missed_group": missed,
                "miss_reasons": dict(Counter(row[f"{missed}_raw_reason"] for row in agreed)),
                "qualified_raw_score": paired_delta(agreed, "raw_best_qualified_score"),
                "raw_max_iou": paired_delta(agreed, "raw_max_iou"),
                "targets_by_video": dict(Counter(row["video"] for row in rows)),
            }
        summary["classes"][category] = outcomes
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["classes"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("--gpu", type=int, choices=range(4), help="Physical GPU index")
    parser.add_argument("--allow-shared-gpu", action="store_true")
    parser.add_argument("--check", action="store_true", help="Smoke-test one frame per class, outcome and video on CPU")
    args = parser.parse_args()
    if args.allow_shared_gpu and args.gpu is None:
        parser.error("--allow-shared-gpu requires --gpu")
    if args.check and args.gpu is not None:
        parser.error("--check runs on CPU")
    uuid = subprocess.check_output(
        ["nvidia-smi", "-i", str(args.gpu), "--query-gpu=uuid", "--format=csv,noheader"], text=True,
    ).strip() if args.gpu is not None else None
    configure_cuda_visibility(uuid, args.allow_shared_gpu, cpu=uuid is None)
    evaluation = args.evaluation.resolve(strict=True)
    if args.check:
        with TemporaryDirectory(prefix="ab_test_raw_check_") as temp:
            run(evaluation, Path(temp), uuid, check=True)
        return
    output = Path(mkdtemp(prefix="short_edge_raw_", dir=evaluation / "official_test"))
    print(f"Output directory: {output}", flush=True)
    run(evaluation, output, uuid, check=False)
    print(f"Completed: {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()

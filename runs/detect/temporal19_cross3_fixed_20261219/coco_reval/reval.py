"""Reevaluate one temporal19 best.pt with pycocotools COCOeval.

The YOLO validation pass exports the exact post-NMS boxes used for its metrics.
COCOeval then scores those boxes against the same TEST labels in RGB coordinates.
"""

import argparse
import hashlib
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path


def make_ground_truth(data, destination):
    from PIL import Image

    root = Path(data["path"])
    split = Path(data["test"])
    entries = [line.strip() for line in split.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(entries) == 1713, f"Unexpected TEST size: {len(entries)}"
    assert len(entries) == len(set(entries)), "Repeated TEST entries"
    images, annotations, image_ids = [], [], set()
    label_counts = {1: 0, 2: 0}
    for entry in entries:
        rel = Path(entry)
        image = root / data["rgb_dir"] / rel.with_suffix(data["image_ext"])
        label = root / data["label_dir"] / rel.with_suffix(".txt")
        image_id = rel.stem
        assert image_id not in image_ids, f"Repeated image ID: {image_id}"
        image_ids.add(image_id)
        with Image.open(image) as source:
            width, height = source.size
        images.append({"id": image_id, "file_name": str(image), "width": width, "height": height})
        if not label.is_file():
            continue
        for line in label.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if not fields:
                continue
            assert len(fields) == 5, (label, line)
            cls = int(fields[0])
            assert cls in (0, 1), (label, line)
            cx, cy, w, h = map(float, fields[1:])
            assert w > 0 and h > 0, (label, line)
            box = [(cx - w / 2) * width, (cy - h / 2) * height, w * width, h * height]
            category = cls + 1
            annotations.append({
                "id": len(annotations) + 1, "image_id": image_id,
                "category_id": category, "bbox": box,
                "area": box[2] * box[3], "iscrowd": 0,
            })
            label_counts[category] += 1
    gt = {
        "info": {"description": "RGBT-3M temporal19 fire/person TEST"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "fire"}, {"id": 2, "name": "person"}],
    }
    destination.write_text(json.dumps(gt, ensure_ascii=False), encoding="utf-8")
    return {"images": len(images), "annotations": len(annotations), "label_counts": label_counts,
            "test_sha256": hashlib.sha256(split.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    run = args.run.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(out.parent / "vendor"))
    os.environ["YOLO_CONFIG_DIR"] = str(repo / ".yolo_config")
    os.environ["MPLCONFIGDIR"] = str(repo / ".matplotlib")

    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from ultralytics import YOLO
    from ultralytics.utils import yaml_load

    saved_args = yaml_load(str(run / "args.yaml"))
    data = dict(saved_args["data"])
    assert data["protocol"] == "rgbt3m_temporal" and data["nc"] == 2
    assert data["names"] == {0: "fire", 1: "person"}
    assert Path(data["test"]).is_file()
    gt_file = out / "ground_truth.json"
    counts = make_ground_truth(data, gt_file)

    model = YOLO(str(run / "weights" / "best.pt"))
    ratio = int(data.get("resolution_ratio", 1))
    if hasattr(model.model, "resolution_ratio"):
        model.model.resolution_ratio = ratio
        model.model.yaml["resolution_ratio"] = ratio
    metrics = model.val(
        data=data, split="test", imgsz=[480, 640], batch=1,
        device=args.device, workers=0, half=False, plots=False,
        conf=0.001, iou=0.7, max_det=300, save_json=True,
        project=str(out.parent), name=out.name, exist_ok=True,
    )
    pred_file = out / "predictions.json"
    predictions = json.loads(pred_file.read_text(encoding="utf-8"))
    assert predictions, "No predictions exported"
    known_images = {item["id"] for item in json.loads(gt_file.read_text(encoding="utf-8"))["images"]}
    assert all(item["image_id"] in known_images for item in predictions), "Prediction/GT ID mismatch"
    assert all(item["category_id"] in (1, 2) for item in predictions), "Unknown prediction category"

    coco_gt = COCO(str(gt_file))
    coco_pred = coco_gt.loadRes(str(pred_file))
    evaluator = COCOeval(coco_gt, coco_pred, "bbox")
    evaluator.params.imgIds = sorted(known_images)
    evaluator.params.catIds = [1, 2]
    with (out / "cocoeval_stdout.txt").open("w", encoding="utf-8") as log, redirect_stdout(log):
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    precision = evaluator.eval["precision"]
    per_class = {}
    for index, name in enumerate(("fire", "person")):
        ap = precision[:, :, index, 0, 2]
        ap_small = precision[:, :, index, 1, 2]
        per_class[name] = {
            "AP50-95": float(ap[ap > -1].mean()) if np.any(ap > -1) else None,
            "AP_small": float(ap_small[ap_small > -1].mean()) if np.any(ap_small > -1) else None,
        }
    result = {
        "group": run.name, "checkpoint": str(run / "weights" / "best.pt"),
        "device": args.device, "counts": counts, "predictions": len(predictions),
        "inference": {"imgsz": [480, 640], "batch": 1, "conf": 0.001,
                      "iou": 0.7, "max_det": 300, "half": False},
        "cocoeval": {"AP50-95": float(evaluator.stats[0]), "AP50": float(evaluator.stats[1]),
                     "AP75": float(evaluator.stats[2]), "AP_small": float(evaluator.stats[3]),
                     "AP_medium": float(evaluator.stats[4]), "AP_large": float(evaluator.stats[5]),
                     "max_dets": evaluator.params.maxDets, "per_class": per_class},
        "ultralytics_same_pass": {key: float(value) for key, value in metrics.results_dict.items()},
        "ultralytics_original": json.loads((run / "test_metrics.json").read_text(encoding="utf-8")),
    }
    (out / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"group": run.name, "counts": counts, "cocoeval": result["cocoeval"],
                      "ultralytics_same_pass": result["ultralytics_same_pass"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

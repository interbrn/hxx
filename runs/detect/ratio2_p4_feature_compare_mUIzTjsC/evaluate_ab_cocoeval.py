"""Evaluate the archived Protocol A A/B weights with COCOeval on VAL and TEST."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory, mkdtemp

from trace_ab import BASE, GROUPS, IMAGE_SIZE, ROOT, load_archives
from tools.ratio2_ab_small_fire import coco_tools
from tools.ratio2_complement_runtime import (
    EVAL_CONF, EVAL_IOU, MAX_DET, check_cuda_visibility, configure_cuda_visibility,
)

SPLIT_ROOT = ROOT / "splits/rgbt3m_protocol_a"
TEST_REFERENCE = ROOT / "runs/detect/protocol_a_test38_ki078tab/run_manifest.json"
SPLITS = {"internal_val": ("val", 1200, {1:1209, 2:633}), "official_test": ("test", 3366, {1:3401, 2:1739})}
CLASS_IDS = {"fire": 1, "person": 2}


def write_json(path, value):
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def coco_bbox(coords):
    x1, y1, x2, y2 = coords
    return [x1, y1, x2-x1, y2-y1]


def score_predictions(gt_path, prediction_path, predictions_exist):
    import numpy as np

    Coco, CocoEval = coco_tools()
    with redirect_stdout(io.StringIO()):
        gt = Coco(str(gt_path))
        if predictions_exist:
            dt = gt.loadRes(str(prediction_path))
        else:
            dt = Coco()
            dt.dataset = {**gt.dataset, "annotations": []}
            dt.createIndex()
        evaluator = CocoEval(gt, dt, "bbox")
        small = evaluator.params.areaRngLbl.index("small")
        evaluator.params.areaRng[small][1] = math.nextafter(1024.0, 0.0)
        evaluator.evaluate()
        evaluator.accumulate()

    precision = evaluator.eval["precision"]
    all_sizes = evaluator.params.areaRngLbl.index("all")
    max_det = evaluator.params.maxDets.index(100)
    iou50 = int(np.flatnonzero(np.isclose(evaluator.params.iouThrs, 0.50))[0])
    iou75 = int(np.flatnonzero(np.isclose(evaluator.params.iouThrs, 0.75))[0])

    def ap(matrix):
        valid = matrix[matrix >= 0]
        return float(valid.mean()) if valid.size else None

    metrics = {}
    for name, category in {"overall": slice(None), **CLASS_IDS, "small_fire": CLASS_IDS["fire"]}.items():
        area = small if name == "small_fire" else all_sizes
        category_index = category if isinstance(category, slice) else evaluator.params.catIds.index(category)
        values = precision[:, :, category_index, area, max_det]
        metrics[name] = {"AP50": ap(values[iou50]), "AP75": ap(values[iou75]), "AP50-95": ap(values)}
    return metrics


def evaluate_split(output, split_name, list_path, data, models, device, check, groups=GROUPS):
    import torch
    from ultralytics.models.yolo.detect.val import DetectionValidator

    split, image_count, category_counts = SPLITS[split_name]
    keys = [line.strip() for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(keys) != image_count or len(set(keys)) != image_count:
        raise RuntimeError(f"Unexpected number of distinct images in {list_path}")
    if check:
        keys = keys[::max(1, image_count//8)][:8]
        list_path = output / "check_images.txt"
        list_path.write_text("\n".join(keys) + "\n", encoding="utf-8")

    validator = DetectionValidator(save_dir=output, args={
        "split": split, "imgsz": list(IMAGE_SIZE), "batch": 1, "workers": 0, "half": False,
        "conf": EVAL_CONF, "iou": EVAL_IOU, "max_det": MAX_DET, "rect": True, "plots": False,
    })
    validator.device, validator.training, validator.stride = device, False, 32
    validator.data = {**data, split: str(list_path), "cache_dir": str(output / "cache")}
    loader = validator.get_dataloader(str(list_path), 1)
    validator.dataloader = loader
    validator.init_metrics(next(iter(models.values())))
    if len(loader.dataset) != len(keys):
        raise RuntimeError(f"Loader retained {len(loader.dataset)} of {len(keys)} pairs in {split_name}")

    height, width = IMAGE_SIZE
    rgb_root = (Path(data["path"]) / data["rgb_dir"]).resolve()
    image_ids = {key: index for index,key in enumerate(keys, 1)}
    images, annotations = [], []
    predictions = {group: [] for group in groups}
    visited = set()
    with torch.inference_mode():
        for step, batch in enumerate(loader, 1):
            batch = validator.preprocess(batch)
            prepared = validator._prepare_batch(0, batch)
            if tuple(prepared["ori_shape"]) != IMAGE_SIZE or tuple(prepared["imgsz"]) != IMAGE_SIZE:
                raise RuntimeError("Unexpected Protocol A image geometry")
            path = Path(batch["im_file"][0]).resolve()
            key = path.relative_to(rgb_root).with_suffix("").as_posix()
            image_id = image_ids[key]
            if image_id in visited:
                raise RuntimeError(f"Duplicate image in loader: {key}")
            visited.add(image_id)
            images.append({"id": image_id, "file_name": str(path), "width": width, "height": height})
            for coords, label in zip(prepared["bbox"].tolist(), prepared["cls"].tolist(), strict=True):
                bbox = coco_bbox(coords)
                annotations.append({"id": len(annotations)+1, "image_id": image_id,
                                    "category_id": int(label)+1, "bbox": bbox,
                                    "area": bbox[2]*bbox[3], "iscrowd": 0})
            for group, model in models.items():
                raw = model(batch["img"])
                kept = validator._prepare_pred(validator.postprocess(raw)[0], prepared)
                for x1,y1,x2,y2,score,label in kept.tolist():
                    predictions[group].append({
                        "image_id": image_id, "category_id": int(label)+1,
                        "bbox": coco_bbox((x1,y1,x2,y2)), "score": score,
                    })
            if step % 100 == 0 or step == len(keys):
                print(f"{split_name}: {step}/{len(keys)} pairs, models {list(groups)}", flush=True)

    observed = Counter(item["category_id"] for item in annotations)
    if not check and observed != category_counts:
        raise RuntimeError(f"Unexpected annotation counts in {split_name}: {observed}")
    gt_path = output / "ground_truth.json"
    write_json(gt_path, {"info": {}, "images": images, "annotations": annotations,
                         "categories": [{"id": value, "name": key} for key,value in CLASS_IDS.items()]})

    results = {}
    for group in groups:
        pred_path = output / f"{group}_predictions.json"
        write_json(pred_path, predictions[group])
        metrics = score_predictions(gt_path, pred_path, bool(predictions[group]))
        result = {"images": len(images), "labels": dict(observed), "predictions": len(predictions[group]),
                  "groups": metrics}
        write_json(output / f"{group}_metrics.json", result)
        results[group] = result
    return results


def run(output, gpu_uuid, check):
    import torch
    from tools.run_ratio2_extensions import sha256

    torch.set_num_threads(2)
    if gpu_uuid:
        check_cuda_visibility(gpu_uuid, torch.cuda.device_count())
    device = torch.device("cuda:0" if gpu_uuid else "cpu")
    archives = load_archives()
    models = {group: archive.model(device).eval() for group,archive in archives.items()}
    test = SPLIT_ROOT / "test.txt"
    if sha256(test) != json.loads(TEST_REFERENCE.read_text())["test_sha256"]:
        raise RuntimeError("Official TEST image list differs from the recorded benchmark")
    lists = {"internal_val": Path(archives["A"].data["val"]), "official_test": test}
    write_json(output / "manifest.json", {
        "evaluator": "COCOeval",
        "weights": {group: archive.manifest() for group,archive in archives.items()},
        "splits": {name: {"path": str(path), "sha256": sha256(path)} for name,path in lists.items()},
        "nms": {"conf": EVAL_CONF, "iou": EVAL_IOU, "max_det": MAX_DET},
        "coco_max_det": 100,
        "small_fire_area_px2_lt": 1024,
        "gpu_uuid": gpu_uuid,
        "smoke_test": check,
    })

    summary = {}
    for split_name, path in lists.items():
        folder = output / split_name
        folder.mkdir()
        summary[split_name] = evaluate_split(folder, split_name, path, archives["A"].data, models, device, check)
    write_json(output / "summary.json", summary)
    for split_name, groups in summary.items():
        for group, result in groups.items():
            values = result["groups"]["overall"]
            scores = "  ".join(f"{name}={value:.2%}" for name,value in values.items() if value is not None)
            print(f"{split_name:14} {group}  {scores}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, choices=range(4), help="Physical GPU index")
    parser.add_argument("--allow-shared-gpu", action="store_true")
    parser.add_argument("--check", action="store_true", help="Smoke-test both split loaders on CPU")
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
        with TemporaryDirectory(prefix="ab_coco_check_") as temp:
            run(Path(temp), uuid, check=True)
        return
    output = Path(mkdtemp(prefix="ab_cocoeval_val_test_", dir=BASE))
    print(f"Output directory: {output}", flush=True)
    run(output, uuid, check=False)
    print(f"Completed: {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()

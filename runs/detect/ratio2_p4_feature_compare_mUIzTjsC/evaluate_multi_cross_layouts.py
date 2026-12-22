"""Fill the ten missing cross-layer evaluations on the archived Protocol A TEST."""
import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import evaluate_cross_layouts as common
from evaluate_ab_cocoeval import coco_bbox, score_predictions, write_json
from trace_ab import BASE, IMAGE_SIZE
from tools.ratio2_complement_runtime import (
    EVAL_CONF, EVAL_IOU, MAX_DET, configure_cuda_visibility, check_cuda_visibility,
)

MISSING = {
    "P2P5_cross": (("p2", "p5"), "ratio2_cross_layer_p25"),
    "B_P2cross": (("p2", "p3"), "ratio2_cross_layer_p23_concat"),
    "K": (("p3", "p4"), "ratio2_cross_layer_p34"),
    "L": (("p3", "p5"), "ratio2_cross_layer_p35"),
    "J_P3same": (("p4", "p5"), "ratio2_cross_layer_p45"),
    "K_P2cross": (("p2", "p3", "p4"), "ratio2_cross_layer_p234"),
    "L_P2cross": (("p2", "p3", "p5"), "ratio2_cross_layer_p235"),
    "P2P4P5_cross": (("p2", "p4", "p5"), "ratio2_cross_layer_p245"),
    "J": (("p3", "p4", "p5"), "ratio2_cross_layer_p345"),
    "J_P2cross": (("p2", "p3", "p4", "p5"), "ratio2_cross_layer_p2345"),
}
PRIOR = BASE / "cross_layout_coco_l6puv3dr"
GROUPS = ("A", *MISSING)


def grouped_annotations(truth):
    rows = defaultdict(list)
    for annotation in truth["annotations"]:
        rows[annotation["image_id"]].append((annotation["category_id"], annotation["bbox"]))
    return rows


def loader_for(path, data, output, batch, device):
    from ultralytics.models.yolo.detect.val import DetectionValidator

    validator = DetectionValidator(save_dir=output, args={
        "split": "test", "imgsz": list(IMAGE_SIZE), "batch": batch,
        "workers": 0, "half": False, "conf": EVAL_CONF, "iou": EVAL_IOU,
        "max_det": MAX_DET, "rect": True, "plots": False,
    })
    validator.device, validator.training, validator.stride = device, False, 32
    validator.data = {**data, "test": str(path), "cache_dir": str(output / "cache")}
    loader = validator.get_dataloader(str(path), batch)
    validator.dataloader = loader
    return validator, loader


def predict(name, model, test, data, output, reference, batch_size, device):
    import torch

    validator, loader = loader_for(test, data, output, batch_size, device)
    validator.init_metrics(model)
    expected = {item["file_name"]: item["id"] for item in reference["images"]}
    gt = grouped_annotations(reference)
    predictions, seen = [], set()
    with torch.inference_mode():
        for batch in loader:
            batch = validator.preprocess(batch)
            results = validator.postprocess(model(batch["img"]))
            for index, raw in enumerate(results):
                path = str(Path(batch["im_file"][index]).resolve())
                image_id = expected[path]
                if image_id in seen:
                    raise RuntimeError(f"Duplicate image {path}")
                seen.add(image_id)
                prepared = validator._prepare_batch(index, batch)
                if tuple(prepared["ori_shape"]) != IMAGE_SIZE or tuple(prepared["imgsz"]) != IMAGE_SIZE:
                    raise RuntimeError(f"Image geometry changed for {path}")
                labels = [(int(label)+1, coco_bbox(coords)) for coords,label in
                          zip(prepared["bbox"].tolist(), prepared["cls"].tolist(), strict=True)]
                if labels != gt[image_id]:
                    raise RuntimeError(f"Ground-truth annotations changed for {path}")
                for x1,y1,x2,y2,score,label in validator._prepare_pred(raw, prepared).tolist():
                    predictions.append({"image_id": image_id, "category_id": int(label)+1,
                                        "bbox": coco_bbox((x1,y1,x2,y2)), "score":score})
            if len(seen)//400 != (len(seen)-len(results))//400 or len(seen) == len(expected):
                print(f"{name}: {len(seen)}/{len(expected)} images", flush=True)
    if seen != set(expected.values()):
        raise RuntimeError(f"{name}: evaluated an incomplete split")
    return predictions


def run(output, uuid, check, batch_size, selected):
    import torch
    from tools.run_ratio2_extensions import sha256

    torch.set_num_threads(2)
    if uuid:
        check_cuda_visibility(uuid, torch.cuda.device_count())
    device = torch.device("cuda:0" if uuid else "cpu")
    common.LAYOUTS.update(MISSING)
    archives = common.detector_archives()
    reference = common.read_json(common.REFERENCE / "manifest.json")
    test = Path(reference["splits"]["official_test"]["path"])
    digest = sha256(test)
    if digest != reference["splits"]["official_test"]["sha256"]:
        raise RuntimeError("Official TEST list changed")
    if reference["nms"] != {"conf": EVAL_CONF, "iou": EVAL_IOU, "max_det": MAX_DET} or reference["coco_max_det"] != 100:
        raise RuntimeError("Archived NMS or COCO maxDets changed")
    gt = common.read_json(common.REFERENCE / "official_test/ground_truth.json")
    if check:
        keys = test.read_text(encoding="utf-8").splitlines()[::199]
        test = output / "sample.txt"
        test.write_text("\n".join(keys)+"\n", encoding="utf-8")
        rgb_root = (Path(archives["A"].data["path"]) / archives["A"].data["rgb_dir"]).resolve()
        images = [item for item in gt["images"]
                  if Path(item["file_name"]).relative_to(rgb_root).with_suffix("").as_posix() in set(keys)]
        subset = {item["id"] for item in images}
        gt = {**gt, "images": images, "annotations": [r for r in gt["annotations"] if r["image_id"] in subset]}
    gt_path = output / "ground_truth.json"
    write_json(gt_path, gt)
    write_json(output / "manifest.json", {
        "source_eval": str(PRIOR), "test_sha256": digest, "nms":reference["nms"],
        "evaluator": "COCOeval", "coco_max_det": 100, "batch": batch_size,
        "groups": {name: archives[name].manifest() for name in selected},
        "script_sha256": sha256(Path(__file__)), "gpu_uuid": uuid, "smoke_test": check,
    })
    for name in selected:
        model = archives[name].model(device).eval()
        if name in MISSING:
            common.verify_routing(name, model)
        folder = output / name
        folder.mkdir(exist_ok=True)
        pred_path = folder / f"{name}_predictions.json"
        metric_path = folder / f"{name}_metrics.json"
        preds = predict(name, model, test, archives[name].data, output, gt, batch_size, device)
        write_json(pred_path, preds)
        metrics = score_predictions(gt_path, pred_path, bool(preds))
        write_json(metric_path, {"images":len(gt["images"]), "predictions":len(preds), "groups":metrics})
        print(f"{name} COMPLETE {json.dumps(metrics, separators=(',',':'))}", flush=True)
        del model
    print(f"Completed TEST evaluations: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, choices=range(4))
    parser.add_argument("--allow-shared-gpu", action="store_true")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    args = parser.parse_args()
    if args.batch < 1 or len(set(args.groups)) != len(args.groups):
        parser.error("Use a positive batch size and unique group names")
    if args.allow_shared_gpu and args.gpu is None:
        parser.error("--allow-shared-gpu requires --gpu")
    uuid = subprocess.check_output(
        ["nvidia-smi", "-i", str(args.gpu), "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
    ).strip() if args.gpu is not None else None
    configure_cuda_visibility(uuid, args.allow_shared_gpu, cpu=uuid is None)
    if args.check:
        with TemporaryDirectory(prefix="multi_cross_check_") as temporary:
            run(Path(temporary), uuid, True, args.batch, args.groups)
    else:
        output = Path(mkdtemp(prefix="cross_layout_multi_coco_", dir=BASE))
        print(f"Output: {output}", flush=True)
        run(output, uuid, False, args.batch, args.groups)


if __name__ == "__main__":
    main()

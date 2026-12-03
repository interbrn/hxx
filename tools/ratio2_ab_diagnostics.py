"""Pair inspection and internal-validation diagnostics for the Protocol A concatenation A/B."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import torch
from PIL import Image, ImageDraw

from tools.test_checkpoint import YOLO, resolve_project_path, resolve_split_paths, yaml_load
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils.metrics import box_iou

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECTION_KEY = "fusion_convs.p3.ir_project.weight"
FIRE_CONF = 0.25
MATCH_IOU = 0.50
SMALL_AREA = 32**2
RGB_SIZE = (640, 480)
IR_SIZE = (320, 240)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def shared_init_digest(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if name == PROJECTION_KEY:
            continue
        digest.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}\n".encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def verify_training_initialization(trainer, expected):
    actual = shared_init_digest(trainer.model)
    write_json(trainer.save_dir / "shared_initialization.json", {"expected": expected, "actual": actual})
    if actual != expected:
        raise RuntimeError(f"共享初始权重校验失败：{actual} != {expected}，训练尚未开始。")
    print(f"共享初始权重 SHA256 {actual}", flush=True)


def load_data(config, data_root):
    data = yaml_load(str(resolve_project_path(config)))
    resolve_split_paths(data, data_root)
    if data.get("protocol") != "rgbt3m_a" or data.get("resolution_ratio") != 2:
        raise ValueError("A/B 入口要求 RGBT-3M 协议 A 的 2∶1 数据配置。")
    data.pop("test", None)
    data.update(
        path=str(data_root), img_size=[480, 640], rgb_size=[480, 640], ir_size=[240, 320],
        cache_dir=str(PROJECT_ROOT / ".dataset_cache"),
    )
    return data


def draw_pairs(data, examples, output):
    if not examples:
        return
    root = Path(data["path"])
    sheet = Image.new("RGB", (1280, 509 * len(examples)), "white")
    header = ImageDraw.Draw(sheet)
    for i, row in enumerate(examples):
        rgb_file = Path(row["rgb"]).resolve()
        relative = rgb_file.relative_to((root / data.get("rgb_dir", "RGB")).resolve())
        ir_file = root / data.get("thermal_dir", "IR") / relative
        top = 509 * i
        header.text((8, top + 8), f"{relative} | RGB left / IR right | {row['title']}", fill="black")
        for image_path, left in ((rgb_file, 0), (ir_file, RGB_SIZE[0])):
            image = cv2.imread(str(image_path))
            if image is None:
                raise FileNotFoundError(f"无法读取配对图像：{image_path}")
            if left:
                image = cv2.resize(image, IR_SIZE, interpolation=cv2.INTER_AREA)
                image = cv2.resize(image, RGB_SIZE, interpolation=cv2.INTER_NEAREST)
            else:
                image = cv2.resize(image, RGB_SIZE, interpolation=cv2.INTER_LINEAR)
            panel = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(panel)
            for color, boxes in row["boxes"].items():
                for box in boxes:
                    draw.rectangle(box[:4], outline=color, width=2)
            sheet.paste(panel, (left, top + 24))
    sheet.save(output)


def inspect_real_pairs(data, output):
    """Select up to six fire examples, preferring boxes below 32² RGB pixels."""
    root = Path(data["path"])
    frames = Path(data["val"]).read_text(encoding="utf-8-sig").splitlines()
    rgb_root = root / data.get("rgb_dir", "RGB")
    label_root = root / data.get("label_dir", "labels_fire_person")
    image_ext = "." + data.get("image_ext", ".jpg").lstrip(".")
    examples = []
    for line in frames:
        if not line.strip():
            continue
        frame = Path(line.strip())
        labels = label_root / frame.with_suffix(".txt")
        if not labels.is_file():
            continue
        for row in labels.read_text(encoding="utf-8-sig").splitlines():
            fields = row.split()
            if fields and fields[0] == "0":
                cx, cy, w, h = map(float, fields[1:5])
                area = w * 640 * h * 480
                box = [(cx-w/2)*640, (cy-h/2)*480, (cx+w/2)*640, (cy+h/2)*480]
                examples.append({
                    "rgb": str(rgb_root / frame.with_suffix(image_ext)),
                    "title": f"fire label, area {area:.0f} px^2",
                    "area": area,
                    "boxes": {"lime": [box]},
                })
                break
    pool = [item for item in examples if item["area"] < SMALL_AREA] or examples
    if not pool:
        raise ValueError("内部验证清单里没有可用于查看的火焰标注。")
    count = min(6, len(pool))
    selected = [pool[round(i * (len(pool) - 1) / max(1, count - 1))] for i in range(count)]
    draw_pairs(data, selected, output)


def unmatched_fire_boxes(predictions, truth):
    """Match fire boxes one-to-one in descending confidence order."""
    matched_predictions = set()
    matched_truth = set()
    if len(predictions) and len(truth):
        overlaps = box_iou(predictions[:, :4], truth)
        for i in predictions[:, 4].argsort(descending=True).tolist():
            score, j = overlaps[i].max(dim=0)
            if score >= MATCH_IOU:
                matched_predictions.add(i)
                matched_truth.add(int(j))
                overlaps[:, j] = -1
    small = (truth[:, 2] - truth[:, 0]) * (truth[:, 3] - truth[:, 1]) < SMALL_AREA
    misses = [box.tolist() for i, box in enumerate(truth) if bool(small[i]) and i not in matched_truth]
    false_positives = [box[:5].tolist() for i, box in enumerate(predictions) if i not in matched_predictions]
    return int(small.sum()), misses, false_positives


class FireDiagnosticsValidator(DetectionValidator):
    """Reuse the normal evaluator for AP and record fixed-threshold errors."""

    def init_metrics(self, model):
        super().init_metrics(model)
        self.small_count = 0
        self.errors = []

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        for i, pred in enumerate(preds):
            prepared = self._prepare_batch(i, batch)
            truth = prepared["bbox"][prepared["cls"] == 0].cpu()
            fire = pred[(pred[:, 5] == 0) & (pred[:, 4] >= FIRE_CONF)]
            predictions = self._prepare_pred(fire, prepared).cpu()
            count, misses, false_positives = unmatched_fire_boxes(predictions, truth)
            self.small_count += count
            if misses or false_positives:
                self.errors.append({
                    "rgb": batch["im_file"][i],
                    "fire_labels": truth.tolist(),
                    "small_fire_misses": misses,
                    "fire_false_positive_candidates": false_positives,
                })


def write_validation_results(validator):
    box = validator.metrics.box
    rows = {int(class_id): i for i, class_id in enumerate(box.ap_class_index)}
    fire_row = rows.get(0)
    errors = validator.errors
    misses = sum(len(row["small_fire_misses"]) for row in errors)
    false_positives = sum(len(row["fire_false_positive_candidates"]) for row in errors)
    result = {
        "split": "internal_val",
        "images": validator.seen,
        "mAP50-95": float(box.map),
        "mAP75": float(box.map75),
        "fire_AP75": float(box.all_ap[fire_row, 5]) if fire_row is not None else 0.0,
        "small_fire_area_px2_lt": SMALL_AREA,
        "error_confidence_min": FIRE_CONF,
        "error_match_iou_min": MATCH_IOU,
        "small_fire_boxes": validator.small_count,
        "small_fire_missed": misses,
        "small_fire_recall": 1 - misses / validator.small_count if validator.small_count else None,
        "fire_false_positive_candidates": false_positives,
    }
    output = validator.save_dir
    write_json(output / "internal_val_metrics.json", result)
    with (output / "fire_errors.jsonl").open("w", encoding="utf-8") as handle:
        for row in errors:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    review = []
    for row in errors:
        for key, color in (("small_fire_misses", "red"), ("fire_false_positive_candidates", "orange")):
            if row[key]:
                review.append({
                    "rgb": row["rgb"], "title": key, "boxes": {"lime": row["fire_labels"], color: row[key]},
                })
    # Reserve up to three examples for each error type.
    samples = [row for row in review if row["title"] == "small_fire_misses"][:3]
    samples += [row for row in review if row["title"] == "fire_false_positive_candidates"][:3]
    draw_pairs(validator.data, samples, output / "fire_error_examples.png")
    print(json.dumps(result, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    data = load_data(args.data, args.data_root.resolve())
    model = YOLO(str(args.weights))
    model.add_callback("on_val_end", write_validation_results)
    model.val(
        validator=FireDiagnosticsValidator, data=data, split="val", imgsz=[480, 640],
        device=args.device, batch=1, workers=0, half=False, conf=0.001, iou=0.7,
        max_det=300, plots=False, project=str(args.project), name="internal_val",
    )


if __name__ == "__main__":
    main()

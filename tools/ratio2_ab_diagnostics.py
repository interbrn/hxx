"""Pair inspection and internal-validation diagnostics for the Protocol A concatenation A/B."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import torch
from PIL import Image, ImageDraw

from tools.ratio2_ab_small_fire import SmallFireAP, coco_tools
from tools.test_checkpoint import YOLO, resolve_project_path, resolve_split_paths, yaml_load
from ultralytics.models.yolo.detect.train import ProtocolADetectionTrainer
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


def shared_init_digest(model, *, include_projection=False):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if name == PROJECTION_KEY and not include_projection:
            continue
        digest.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}\n".encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class Ratio2ComparisonTrainer(ProtocolADetectionTrainer):
    """Load an identical set of weights before building the optimizer or EMA."""

    def __init__(self, *args, initialization, **kwargs):
        self.initialization = initialization
        super().__init__(*args, **kwargs)

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        initial = torch.load(self.initialization, map_location="cpu", weights_only=True)
        state = dict(initial["shared"])
        if PROJECTION_KEY in model.state_dict():
            state[PROJECTION_KEY] = initial["projection"]
        model.load_state_dict(state, strict=True)
        return model


def verify_training_initialization(trainer, expected, include_projection=False):
    actual = shared_init_digest(trainer.model, include_projection=include_projection)
    projection = trainer.model.state_dict().get(PROJECTION_KEY)
    projection_digest = (
        hashlib.sha256(projection.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        if projection is not None else None
    )
    write_json(trainer.save_dir / "shared_initialization.json", {
        "expected": expected, "actual": actual, "projection_sha256": projection_digest,
        **({"includes_projection": True} if include_projection else {}),
    })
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


def draw_feature_grid(draw, center):
    """Overlay the nominal stride-8 grid on the shared 640×480 canvas."""
    x, y = center
    column, row = int(x // 8), int(y // 8)
    left, right = max(0, column - 3) * 8, min(80, column + 4) * 8
    top, bottom = max(0, row - 3) * 8, min(60, row + 4) * 8
    for gx in range(left, right + 1, 8):
        draw.line((gx, top, gx, bottom), fill="cyan")
    for gy in range(top, bottom + 1, 8):
        draw.line((left, gy, right, gy), fill="cyan")
    draw.line((x - 3, y, x + 3, y), fill="yellow", width=2)
    draw.line((x, y - 3, x, y + 3), fill="yellow", width=2)


def draw_pairs(data, examples, output, columns=1):
    if not examples:
        return
    root = Path(data["path"])
    rows = (len(examples) + columns - 1) // columns
    sheet = Image.new("RGB", (1280 * columns, 509 * rows), "white")
    header = ImageDraw.Draw(sheet)
    for i, row in enumerate(examples):
        rgb_file = Path(row["rgb"]).resolve()
        relative = rgb_file.relative_to((root / data.get("rgb_dir", "RGB")).resolve())
        ir_file = root / data.get("thermal_dir", "IR") / relative
        column_left = 1280 * (i % columns)
        top = 509 * (i // columns)
        header.text((column_left + 8, top + 8), f"{relative} | RGB left / IR right | {row['title']}", fill="black")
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
            if "grid_center" in row:
                draw_feature_grid(draw, row["grid_center"])
            for color, boxes in row["boxes"].items():
                for box in boxes:
                    draw.rectangle(box[:4], outline=color, width=2)
            sheet.paste(panel, (column_left + left, top + 24))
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
                    "title": f"fire area {area:.0f} px^2 | nominal cell ({int(cx*80)}, {int(cy*60)})",
                    "area": area,
                    "grid_center": (cx * 640, cy * 480),
                    "edge_distance": min(cx * 640, (1-cx) * 640, cy * 480, (1-cy) * 480),
                    "boxes": {"lime": [box]},
                })
                break
    pool = [item for item in examples if item["area"] < SMALL_AREA] or examples
    if not pool:
        raise ValueError("内部验证清单里没有可用于查看的火焰标注。")
    count = min(6, len(pool))
    selected = [pool[round(i * (len(pool) - 1) / max(1, count - 1))] for i in range(count)]
    edge_cases = sorted(pool, key=lambda item: item["edge_distance"])
    edge_selected = []
    videos = set()
    for item in edge_cases:
        video = Path(item["rgb"]).stem.partition("_frame_")[0]
        if video not in videos:
            edge_selected.append(item)
            videos.add(video)
        if len(edge_selected) == 3:
            break
    selected = edge_selected + [item for item in selected if item not in edge_selected]
    draw_pairs(data, selected[:6], output)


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
        self.small_fire_ap = SmallFireAP(SMALL_AREA)

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        for i, pred in enumerate(preds):
            prepared = self._prepare_batch(i, batch)
            truth = prepared["bbox"][prepared["cls"] == 0].cpu()
            fire = self._prepare_pred(pred[pred[:, 5] == 0], prepared).cpu()
            self.small_fire_ap.add(truth, fire)
            retained = fire[fire[:, 4] >= FIRE_CONF]
            count, misses, false_positives = unmatched_fire_boxes(retained, truth)
            self.small_count += count
            self.errors.append({
                "rgb": batch["im_file"][i],
                "fire_labels": truth.tolist(),
                "fire_predictions_at_threshold": retained[:, :5].tolist(),
                "small_fire_misses": misses,
                "fire_false_positive_candidates": false_positives,
            })


def write_validation_results(validator, *, split="internal_val", metrics_filename="internal_val_metrics.json"):
    box = validator.metrics.box
    rows = {int(class_id): i for i, class_id in enumerate(box.ap_class_index)}
    fire_row = rows.get(0)
    errors = validator.errors
    misses = sum(len(row["small_fire_misses"]) for row in errors)
    false_positives = sum(len(row["fire_false_positive_candidates"]) for row in errors)
    result = {
        "split": split,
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
        "inference_ms_per_image": float(validator.speed["inference"]),
        **validator.small_fire_ap.metrics(),
    }
    output = validator.save_dir
    write_json(output / metrics_filename, result)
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


def write_same_frame_comparison(data, results, output):
    """For frames with unequal error counts, show all runs on the same RGB/IR pair."""
    by_group = {}
    all_frames = {}
    for group, validation in results.items():
        path = Path(validation) / "fire_errors.jsonl"
        by_frame = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            by_frame[row["rgb"]] = row
            all_frames[row["rgb"]] = row["fire_labels"]
        by_group[group] = by_frame

    def counts(row):
        return len(row.get("small_fire_misses", [])), len(row.get("fire_false_positive_candidates", []))

    def disagreement(frame):
        metrics = [counts(rows.get(frame, {})) for rows in by_group.values()]
        return sum(max(values) - min(values) for values in zip(*metrics))

    frames = [frame for frame in all_frames if any(any(counts(rows.get(frame, {}))) for rows in by_group.values())]
    frames.sort(key=lambda frame: (-disagreement(frame), frame))
    examples = []
    for frame in frames[:4]:
        for group, rows in by_group.items():
            row = rows.get(frame, {})
            misses, false_positives = counts(row)
            examples.append({
                "rgb": frame,
                "title": f"{group} | small misses {misses} | fire FP candidates {false_positives}",
                "boxes": {
                    "cyan": row.get("fire_predictions_at_threshold", []),
                    "lime": all_frames[frame],
                    "red": row.get("small_fire_misses", []),
                    "orange": row.get("fire_false_positive_candidates", []),
                },
            })
    draw_pairs(data, examples, output, columns=len(by_group))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--coco-eval-deps", type=Path)
    args = parser.parse_args()
    coco_tools(args.coco_eval_deps)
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

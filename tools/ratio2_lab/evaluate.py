"""Use the project's normal paired validator for single and combined detections."""

from pathlib import Path

import torch

from tools.ratio2_ab_diagnostics import FireDiagnosticsValidator, write_json, write_validation_results
from tools.ratio2_lab.archive import read_json, read_split
from tools.ratio2_complement_runtime import EVAL_CONF, EVAL_IOU, MAX_DET
from ultralytics.utils.ops import Profile


def smoke_rows(data, rows, count):
    """Prefer a small annotated fire in each of several videos for bounded checks."""
    labels = Path(data["path"]) / data.get("label_dir", "labels_fire_person")
    chosen = {}
    for row in rows:
        relative = Path(row)
        video = relative.stem.partition("_frame_")[0]
        label = labels / relative.with_suffix(".txt")
        if not label.is_file():
            continue
        areas = []
        for record in label.read_text(encoding="utf-8-sig").splitlines():
            fields = record.split()
            if len(fields) == 5 and fields[0] == "0":
                areas.append(float(fields[3]) * float(fields[4]) * 640 * 480)
        priority = 2 if any(256 <= area < 1024 for area in areas) else int(any(area < 1024 for area in areas))
        if priority > chosen.get(video, (0, None))[0]:
            chosen[video] = (priority, row)
    preferred = [row for _, row in sorted(chosen.values(), key=lambda x: -x[0])]
    return list(dict.fromkeys(preferred + rows))[:count]


def make_loader(data, split, output, device, model, smoke=None):
    data = dict(data)
    rows = read_split(data[split])
    if smoke is not None:
        if len(rows) < smoke:
            raise ValueError("Smoke sample size exceeds the matching split.")
        rows = smoke_rows(data, rows, smoke)
        sample = output / f"{split}_smoke.txt"
        sample.write_text("\n".join(rows) + "\n", encoding="utf-8")
        data[split] = str(sample)
    evaluator = FireDiagnosticsValidator(save_dir=output, args={
        "split": split, "imgsz": [480, 640], "batch": 1, "workers": 0,
        "half": False, "conf": EVAL_CONF, "iou": EVAL_IOU, "max_det": MAX_DET,
        "plots": False, "rect": True,
    })
    evaluator.device = device
    evaluator.training = False
    evaluator.data = data
    evaluator.stride = max(int(model.stride.max()), 32)
    loader = evaluator.get_dataloader(data[split], 1)
    if len(loader.dataset) != len(rows):
        raise ValueError(f"Paired loader retained {len(loader.dataset)} of {len(rows)} images.")
    evaluator.dataloader = loader
    return evaluator, loader, len(rows)


@torch.inference_mode()
def evaluate(archive, model, exp, args, output, predict, stats):
    device = next(model.parameters()).device
    data = archive.evaluation_data(args.split, output, ratio=model.resolution_ratio)
    validator, loader, expected = make_loader(data, args.split, output, device, model, args.smoke_images)
    validator.init_metrics(model)
    preprocess, forward, postprocess = [Profile(device=device) for _ in range(3)]

    # Warm up only the main detector. Side predictors are timed with their actual workload.
    if args.smoke_images is None:
        model(torch.zeros(1, 6, 480, 640, device=device))

    for i, batch in enumerate(loader, start=1):
        with preprocess:
            batch = validator.preprocess(batch)
        with forward:
            raw = model(batch["img"]) if predict is None else None
        if predict is None:
            with postprocess:
                predictions = validator.postprocess(raw)
        else:
            # For output combinations and ROI, time the entire predictor in one bucket.
            with forward:
                predictions = predict(batch, validator)
        validator.update_metrics(predictions, batch)
        if i % 100 == 0 or i == expected:
            print(f"{exp.name}: {i}/{expected} {args.split} pairs", flush=True)

    if validator.seen != expected:
        raise RuntimeError(f"Expected {expected} evaluated images; saw {validator.seen}.")
    validator.get_stats()
    validator.speed.update({
        "preprocess": 1000 * preprocess.t / expected,
        "inference": 1000 * forward.t / expected,
        "postprocess": 1000 * postprocess.t / expected,
    })
    validator.finalize_metrics()

    label = "official_test" if args.split == "test" else "internal_val"
    if args.smoke_images:
        label += "_smoke"
    filename = "test_metrics.json" if args.split == "test" else "internal_val_metrics.json"
    write_validation_results(validator, split=label, metrics_filename=filename)
    if model.resolution_ratio == 1:
        draw_ratio1_examples(validator)
    path = output / filename
    result = read_json(path)
    box = validator.metrics.box
    result.update(group=exp.name, mAP50=float(box.map50), pipeline_ms_per_image=sum(validator.speed.values()),
                  inference_scope="whole_predictor" if predict else "single_model_forward", **stats)
    for idx, class_id in enumerate(box.ap_class_index):
        name = validator.names[int(class_id)]
        result[f"{name}_AP50-95"] = float(box.all_ap[idx].mean())
        result[f"{name}_AP75"] = float(box.all_ap[idx, 5])
    write_json(path, result)
    print(f"Metrics: {path}", flush=True)
    return result

def draw_ratio1_examples(validator):
    """Replace the legacy 2:1 gallery with the actual 1:1 IR view."""
    from PIL import Image, ImageDraw

    root = Path(validator.data["path"])
    rgb_root = root / validator.data["rgb_dir"]
    ir_root = root / validator.data["thermal_dir"]
    cases = []
    for key, color in (("small_fire_misses", "red"), ("fire_false_positive_candidates", "orange")):
        cases.extend([(row, key, color) for row in validator.errors if row[key]][:3])
    if not cases:
        return
    width, height, title = 640, 480, 24
    canvas = Image.new("RGB", (2 * width, (height + title) * len(cases)), "white")
    heading = ImageDraw.Draw(canvas)
    for index, (row, key, color) in enumerate(cases):
        rgb = Path(row["rgb"])
        ir = ir_root / rgb.relative_to(rgb_root)
        y = index * (height + title)
        heading.text((6, y + 4), f"{rgb.stem} | RGB / 1:1 IR | {key}", fill="black")
        for side, path in enumerate((rgb, ir)):
            with Image.open(path) as source:
                panel = source.convert("RGB")
            width_scale, height_scale = width / panel.width, height / panel.height
            panel = panel.resize((width, height), Image.Resampling.BILINEAR)
            overlay = ImageDraw.Draw(panel)
            for boxes, ink in ((row["fire_labels"], "lime"), (row[key], color)):
                for x1, y1, x2, y2, *_ in boxes:
                    overlay.rectangle((x1 * width_scale, y1 * height_scale, x2 * width_scale, y2 * height_scale),
                                      outline=ink, width=2)
            canvas.paste(panel, (side * width, y + title))
    canvas.save(validator.save_dir / "fire_error_examples.png")

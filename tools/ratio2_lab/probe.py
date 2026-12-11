"""Frozen per-target IR interventions. Ground truth masks are diagnostic only."""

from collections import defaultdict
from contextlib import nullcontext
import csv
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F

from tools.ratio2_ab_diagnostics import FIRE_CONF, MATCH_IOU, SMALL_AREA, draw_pairs, write_json
from tools.ratio2_lab.archive import load_detector, make_run, save_receipt
from tools.ratio2_lab.evaluate import make_loader
from tools.ratio2_complement_runtime import EVAL_CONF, EVAL_IOU, MAX_DET
from tools.run_ratio2_extensions import sha256
from ultralytics.nn.modules.fusion_ratio2_extensions import CrossLayerP3ProductFusion
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.ops import non_max_suppression, scale_boxes, xywh2xyxy


SHIFTS = tuple((dx * pixels, dy * pixels) for pixels in (1, 2) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))


def coarse(x, match_moments=False):
    original = x.float()
    result = F.avg_pool2d(original, 2, stride=2)
    result = F.interpolate(result, size=original.shape[-2:], mode="bilinear", align_corners=False)
    if match_moments:
        axes = (-1, -2)
        std, mean = torch.std_mean(original, dim=axes, unbiased=False, keepdim=True)
        coarse_std, coarse_mean = torch.std_mean(result, dim=axes, unbiased=False, keepdim=True)
        result = (result - coarse_mean) * (std / coarse_std.clamp_min(1e-6)) + mean
    return result.to(x.dtype)


def grid_mask(boxes, height, width, factor=1.0):
    centers, half = boxes[:, :2], boxes[:, 2:] * (factor / 2)
    low, high = centers - half, centers + half
    gy = torch.arange(height, device=boxes.device) / height
    gx = torch.arange(width, device=boxes.device) / width
    # Include every cell that overlaps the box, even when it contains no grid center.
    inside_y = (gy[None, :] + 1 / height > low[:, 1:2]) & (gy[None, :] < high[:, 1:2])
    inside_x = (gx[None, :] + 1 / width > low[:, 0:1]) & (gx[None, :] < high[:, 0:1])
    return (inside_y[:, :, None] & inside_x[:, None, :]).any(dim=0)


def shift_ir(images, dx, dy):
    """Shift packed IR by whole native IR pixels with edge replication."""
    source = F.avg_pool2d(images[:, :3], 2, stride=2)
    height, width = source.shape[-2:]
    yy = (torch.arange(height, device=source.device) - dy).clamp(0, height - 1)
    xx = (torch.arange(width, device=source.device) - dx).clamp(0, width - 1)
    shifted = source.index_select(2, yy).index_select(3, xx)
    packed = shifted.repeat_interleave(2, 2).repeat_interleave(2, 3)
    return torch.cat((packed, images[:, 3:]), dim=1)


def capture(raw, prepared, truth):
    decoded = raw[0]
    boxes = xywh2xyxy(decoded[0, :4].T.float())
    boxes = scale_boxes(prepared["imgsz"], boxes, prepared["ori_shape"], prepared["ratio_pad"])
    logits = decoded[0, 4].float()
    overlaps = box_iou(boxes, truth)
    nms = non_max_suppression(decoded.clone(), EVAL_CONF, EVAL_IOU, multi_label=True, max_det=MAX_DET)[0]
    fire = nms[(nms[:, 5] == 0) & (nms[:, 4] >= FIRE_CONF)].float()
    fire[:, :4] = scale_boxes(prepared["imgsz"], fire[:, :4], prepared["ori_shape"], prepared["ratio_pad"])
    matched = {}
    after_nms = box_iou(fire[:, :4], truth)
    if len(truth):
        for i in fire[:, 4].argsort(descending=True).tolist():
            score, j = after_nms[i].max(dim=0)
            if score >= MATCH_IOU:
                matched[int(j)] = float(fire[i, 4])
                after_nms[:, j] = -1
    return boxes, logits, overlaps, matched, len(fire) - len(matched), fire


def measure(result, index, anchor):
    _, fire, overlaps, matched, _, _ = result
    iou = overlaps[:, index]
    valid = iou >= MATCH_IOU
    return {
        "same_grid_fire_score": float(fire[anchor]),
        "same_grid_iou": float(iou[anchor]),
        "raw_max_iou": float(iou.max()),
        "qualified_fire_score": float(fire[valid].max()) if valid.any() else None,
        "matched_score": matched.get(index),
    }


def summary_rows(rows):
    values = {}
    for field in ("same_grid_fire_score", "same_grid_iou", "raw_max_iou", "qualified_fire_score"):
        deltas = [
            rec["treated_" + field] - rec["native_" + field] for rec in rows
            if rec["treated_" + field] is not None and rec["native_" + field] is not None
        ]
        values[field] = {"paired_targets": len(deltas), "median_change": median(deltas) if deltas else None}
    lost = [r for r in rows if r["native_matched_score"] is not None and r["treated_matched_score"] is None]
    values.update(
        targets=len(rows), lost=len(lost),
        gained=sum(r["native_matched_score"] is None and r["treated_matched_score"] is not None for r in rows),
        lost_no_qualified_box=sum(r["treated_qualified_fire_score"] is None for r in lost),
        lost_low_score=sum(r["treated_qualified_fire_score"] is not None and r["treated_qualified_fire_score"] < FIRE_CONF
                           for r in lost),
        lost_after_candidates=sum(r["treated_qualified_fire_score"] is not None and r["treated_qualified_fire_score"] >= FIRE_CONF
                                  for r in lost),
    )
    return values


@torch.inference_mode()
def run_probe(exp, archive, args, device):
    weights = Path(args.weights or archive.weights).resolve(strict=True)
    model = load_detector(weights, device)
    options = exp.changes
    is_shift = options["mode"] == "shift"
    layer = model.fusion_convs["p3"]
    if model.resolution_ratio != 2 or (not is_shift and not isinstance(layer, CrossLayerP3ProductFusion)):
        raise ValueError("These feature interventions require the B_mul P3 product and 2:1 input.")
    output = make_run(exp.name, f"probe_{args.split}", args.output_root)
    data = archive.evaluation_data(args.split, output)
    save_receipt(output, exp, archive, phase="probe", split=args.split, gpu_uuid=args.gpu_uuid,
                 weights=str(weights), weights_sha256=sha256(weights), smoke_images=args.smoke_images,
                 count_conf=FIRE_CONF, match_iou=MATCH_IOU, uses_ground_truth_masks=options["mode"] == "region")
    val, loader, expected = make_loader(data, args.split, output, device, model, args.smoke_images)

    rows = []
    counts = defaultdict(lambda: {"native_fp_candidates": 0, "treated_fp_candidates": 0})
    examples = []
    for step, batch in enumerate(loader, 1):
        batch = val.preprocess(batch)
        images = batch["img"]
        prepared = val._prepare_batch(0, batch)
        labels = prepared["cls"].flatten()
        truth = prepared["bbox"][labels == 0]
        sizes = truth[:, 2:] - truth[:, :2]
        ids = (sizes.prod(1) < SMALL_AREA).nonzero(as_tuple=True)[0].tolist()
        native = capture(model(images), prepared, truth)
        normalized = batch["bboxes"][batch["batch_idx"].flatten() == 0].to(device)
        target_boxes = normalized[labels == 0][ids]

        def perturb(_module, inputs):
            rgb, main, product = inputs
            if options["mode"] == "region":
                height, width = product.shape[-2:]
                target = grid_mask(target_boxes, height, width)
                ring = grid_mask(target_boxes, height, width, factor=2) & ~grid_mask(normalized, height, width)
                mask = target if options["region"] == "target" else ring
                return rgb, torch.where(mask, coarse(main), main), torch.where(mask, coarse(product), product)
            paths = options.get("paths", ("main", "product"))
            moments = options["mode"] == "moments"
            main = coarse(main, moments) if "main" in paths else main
            product = coarse(product, moments) if "product" in paths else product
            return rgb, main, product

        cases = SHIFTS if is_shift else (None,)
        for shift in cases:
            scenario = f"dx{shift[0]:+d}_dy{shift[1]:+d}" if shift else options["mode"]
            hook = nullcontext() if is_shift else layer.register_forward_pre_hook(perturb)
            with hook:
                treated = capture(model(shift_ir(images, *shift) if is_shift else images), prepared, truth)
            counts[scenario]["native_fp_candidates"] += native[4]
            counts[scenario]["treated_fp_candidates"] += treated[4]
            frame = batch["im_file"][0]
            video = Path(frame).stem.partition("_frame_")[0]
            for target in ids:
                overlaps = native[2][:, target]
                valid = overlaps >= MATCH_IOU
                anchor = int(native[1].masked_fill(~valid, -1).argmax() if valid.any() else overlaps.argmax())
                record = {"rgb": frame, "video": video, "scenario": scenario, "fire_target_index": target,
                          "short_edge_px": float(sizes[target].min()), "native_grid_index": anchor}
                for prefix, result in (("native", native), ("treated", treated)):
                    record.update({f"{prefix}_{key}": value for key, value in measure(result, target, anchor).items()})
                rows.append(record)
                if len(examples) < 6 and record["native_matched_score"] is not None and record["treated_matched_score"] is None:
                    box = truth[target].tolist()
                    examples.append({"rgb": frame, "title": f"{scenario} | native cyan / treated orange",
                                     "boxes": {"lime": [box], "cyan": [native[0][anchor].tolist()],
                                               "orange": [treated[0][anchor].tolist()]}})
        if step % 100 == 0 or step == expected:
            print(f"{exp.name}: {step}/{expected} {args.split} pairs", flush=True)

    if rows:
        with (output / "per_target.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    grouped, videos = defaultdict(list), defaultdict(list)
    for row in rows:
        grouped[row["scenario"]].append(row)
        videos[(row["scenario"], row["video"])].append(row)
    summary = {
        "group": exp.name, "split": args.split, "images": expected,
        "summary": {case: {**summary_rows(grouped[case]), **count} for case, count in counts.items()},
        "by_video": {f"{case}/{video}": summary_rows(items) for (case, video), items in videos.items()},
        "by_target_short_edge": {
            case: {label: summary_rows([r for r in items if low <= r["short_edge_px"] < high])
                   for label, low, high in (("lt8", 0, 8), ("8to16", 8, 16), ("ge16", 16, float("inf")))}
            for case, items in grouped.items()
        },
    }
    write_json(output / "summary.json", summary)
    draw_pairs(data, examples, output / "examples.png")
    print(f"Probe summary: {output / 'summary.json'}", flush=True)
    return summary

"""Test whether B's native IR P2 spatial detail matters at its RGB P3 fusion."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory, mkdtemp

from trace_ab import BASE, IMAGE_SIZE, MATCH_IOU, associate, load_archives, load_targets, trace_boxes
from tools.ratio2_complement_runtime import (
    EVAL_CONF, EVAL_IOU, MAX_DET, check_cuda_visibility, configure_cuda_visibility,
)

B_TRACE = BASE / "trace_ab_changed_aw836op2" / "per_target_trace.csv"


def validation_subset(archive, frames, device, output):
    from ultralytics.models.yolo.detect.val import DetectionValidator

    data = dict(archive.data)
    if frames is not None:
        rgb_root = (Path(data["path"]) / data["rgb_dir"]).resolve()
        keys = {Path(frame).resolve().relative_to(rgb_root).with_suffix("").as_posix() for frame in frames}
        selected = [line for line in Path(data["val"]).read_text(encoding="utf-8").splitlines()
                    if line.strip() in keys]
        if len(selected) != len(keys):
            raise RuntimeError("Some audited frames were not in the archived VAL split")
        subset = output / "val_targets.txt"
        subset.write_text("\n".join(selected) + "\n", encoding="utf-8")
        data["val"] = str(subset)
    data["cache_dir"] = str(output / "cache")
    validator = DetectionValidator(save_dir=output, args={
        "split": "val", "imgsz": list(IMAGE_SIZE), "batch": 1, "workers": 0, "half": False,
        "conf": EVAL_CONF, "iou": EVAL_IOU, "max_det": MAX_DET, "rect": True, "plots": False,
    })
    validator.device, validator.training, validator.data, validator.stride = device, False, data, 32
    loader = validator.get_dataloader(data["val"], 1)
    if frames is not None and len(loader.dataset) != len(frames):
        raise RuntimeError("VAL loader did not retain all selected RGB/IR pairs")
    return validator, loader


def compare_target(native, coarse, gt):
    from ultralytics.utils.metrics import box_iou

    native_iou = box_iou(native[0], gt.unsqueeze(0)).flatten()
    coarse_iou = box_iou(coarse[0], gt.unsqueeze(0)).flatten()
    if native_iou.shape != coarse_iou.shape:
        raise RuntimeError("Decoded prediction grids differ")
    qualified = native_iou >= MATCH_IOU
    # Track the same decoded grid position across the two forward passes.
    index = int(native[1].masked_fill(~qualified, -1).argmax() if qualified.any() else native_iou.argmax())
    row = {"native_grid_index": index, "native_grid_selection": "best_qualified_score" if qualified.any() else "best_iou"}
    for name, iou, raw in (("native", native_iou, native), ("coarse", coarse_iou, coarse)):
        mask = iou >= MATCH_IOU
        row.update({
            f"{name}_same_grid_score": float(raw[1][index]),
            f"{name}_same_grid_iou": float(iou[index]),
            f"{name}_raw_max_iou": float(iou.max()),
            f"{name}_best_qualified_score": float(raw[1][mask].max()) if mask.any() else None,
        })
    return row


def summarize(rows):
    def paired_delta(field):
        pairs = [
            row["coarse_" + field] - row["native_" + field]
            for row in rows if row["native_" + field] is not None and row["coarse_" + field] is not None
        ]
        return {"paired_targets": len(pairs), "median_coarse_minus_native": median(pairs) if pairs else None,
                "decreased": sum(change < 0 for change in pairs)}

    qualified = [row for row in rows if row["native_grid_selection"] == "best_qualified_score"]
    return {
        "targets": len(rows),
        "native_matches": sum(row["native_match_score"] is not None for row in rows),
        "coarse_matches": sum(row["coarse_match_score"] is not None for row in rows),
        "native_replay_disagreements": sum(
            (row["native_match_score"] is not None) != (row["archived_outcome"] in {"recovered", "both_hit"})
            for row in rows
        ),
        "same_grid_fire_score": paired_delta("same_grid_score"),
        "same_grid_iou": paired_delta("same_grid_iou"),
        "best_qualified_fire_score": paired_delta("best_qualified_score"),
        "raw_max_iou": paired_delta("raw_max_iou"),
        "lost_all_qualified_raw_boxes": sum(
            row["native_best_qualified_score"] is not None and row["coarse_best_qualified_score"] is None
            for row in rows
        ),
        "same_grid_score_drop_ge_005_with_abs_iou_change_le_005": sum(
            row["native_same_grid_score"] - row["coarse_same_grid_score"] >= 0.05
            and abs(row["native_same_grid_iou"] - row["coarse_same_grid_iou"]) <= 0.05
            for row in qualified
        ),
    }


def run(output, frames, cutoff, gpu_uuid):
    import torch
    from torch.nn import functional as F
    from ultralytics.nn.modules.cross_layer_concat import CrossLayerConcatFusion

    if gpu_uuid:
        check_cuda_visibility(gpu_uuid, torch.cuda.device_count())
    torch.set_num_threads(2)
    device = torch.device("cuda:0" if gpu_uuid else "cpu")
    archive = load_archives()["B"]
    model = archive.model(device).eval()
    layer = model.fusion_convs["p3"]
    if model.fusion_type != "cross_layer_concat" or model.resolution_ratio != 2 or type(layer) is not CrossLayerConcatFusion:
        raise RuntimeError("Expected original B with native IR P2 routed to RGB P3")
    validator, loader = validation_subset(archive, frames, device, output)
    with B_TRACE.open(encoding="utf-8-sig", newline="") as file:
        previous = {(row["rgb"], int(row["target_index"])): row for row in csv.DictReader(file)}

    calls = 0

    def suppress_ir_detail(module, inputs):
        nonlocal calls
        rgb, ir = inputs
        expected = tuple(dim // 8 for dim in IMAGE_SIZE)
        if rgb.shape[-2:] != expected or ir.shape[-2:] != expected:
            raise RuntimeError(f"Unexpected P3 fusion grids: {rgb.shape[-2:]}, {ir.shape[-2:]}")
        calls += 1
        pooled = F.avg_pool2d(ir, kernel_size=2, stride=2)
        restored = F.interpolate(pooled, size=expected, mode="bilinear", align_corners=False)
        return rgb, restored

    rows = []
    with torch.inference_mode():
        for step, batch in enumerate(loader, 1):
            batch = validator.preprocess(batch)
            prepared = validator._prepare_batch(0, batch)
            if tuple(prepared["ori_shape"]) != IMAGE_SIZE or tuple(prepared["imgsz"]) != IMAGE_SIZE:
                raise RuntimeError("Unexpected original or model image size")
            native = trace_boxes(model(batch["img"]), prepared, validator)
            with layer.register_forward_pre_hook(suppress_ir_detail):
                coarse = trace_boxes(model(batch["img"]), prepared, validator)
            if calls != step:
                raise RuntimeError("Expected exactly one P3 IR perturbation per replayed frame")
            image = batch["im_file"][0]
            truth, labels = prepared["bbox"].cpu(), prepared["cls"].cpu()
            matches = {}
            for name, raw in (("native", native), ("coarse", coarse)):
                matches[name] = {
                    target: (score, iou) for label, score, target, iou
                    in associate(raw[2], truth, labels, range(len(truth)))
                    if label == "fire" and target is not None and score >= cutoff
                }
            for target in frames[image]:
                saved = torch.tensor(target["box"])
                hit = ((truth - saved).abs().amax(dim=1) <= 0.002) & (labels == 0)
                if int(hit.sum()) != 1:
                    raise RuntimeError("Could not identify an archived fire target")
                index = int(hit.nonzero(as_tuple=True)[0][0])
                archived = previous.get((image, index))
                if target["archived_outcome"] in {"recovered", "lost"} and (
                    archived is None or archived["archived_outcome"] != target["archived_outcome"]
                ):
                    raise RuntimeError("Archived A/B outcomes disagree")
                archived = archived or {}
                row = {"rgb": image, "target_index": index, "video": target["video"],
                       "short_edge_px": target["short_edge_px"], "archived_outcome": target["archived_outcome"],
                       "A_reason": archived.get("A_reason"), "B_reason": archived.get("B_reason")}
                row.update(compare_target(native, coarse, truth[index]))
                for name, hits in matches.items():
                    row[f"{name}_match_score"], row[f"{name}_match_iou"] = hits.get(index, (None, None))
                rows.append(row)
            if step % 15 == 0 or step == len(frames):
                print(f"Processed {step}/{len(frames)} frame pairs", flush=True)

    if len(rows) != sum(map(len, frames.values())):
        raise RuntimeError("Did not cover the selected targets")
    with (output / "per_target.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    strata = defaultdict(list)
    outcomes = defaultdict(list)
    for row in rows:
        outcome = row["archived_outcome"]
        outcomes[outcome].append(row)
        strata[f'{row["video"]}_{outcome}'].append(row)
    summary = {
        "split": "internal_val",
        "archive": str(B_TRACE),
        "weights_sha256": archive.manifest()["weights_sha256"],
        "gpu_uuid": gpu_uuid,
        "frames": len(frames),
        "targets": len(rows),
        "intervention": "Only B's P3 IR input: avgpool 60x80 to 30x40, then bilinear back to 60x80 (HxW)",
        "matching_iou": MATCH_IOU,
        "frozen_B_threshold": cutoff,
        "by_outcome": {key: summarize(group) for key, group in sorted(outcomes.items())},
        "by_video_and_outcome": {key: summarize(group) for key, group in sorted(strata.items())},
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    primary = {key: summary["by_video_and_outcome"].get(key)
               for key in ("video3_recovered", "video4_lost")}
    print(json.dumps(summary["by_outcome"] if "both_hit" in outcomes else primary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, choices=range(4), help="Physical GPU index")
    parser.add_argument("--allow-shared-gpu", action="store_true")
    parser.add_argument("--targets", choices=("changed", "all"), default="changed",
                        help="Select just the recovered/lost targets, or all short-edge 8–<16 px targets")
    parser.add_argument("--check", action="store_true", help="Smoke-test one CPU frame per selected stratum")
    args = parser.parse_args()
    if args.allow_shared_gpu and args.gpu is None:
        parser.error("--allow-shared-gpu requires --gpu")
    if args.check and args.gpu is not None:
        parser.error("--check runs on CPU")
    uuid = subprocess.check_output(
        ["nvidia-smi", "-i", str(args.gpu), "--query-gpu=uuid", "--format=csv,noheader"], text=True,
    ).strip() if args.gpu is not None else None
    configure_cuda_visibility(uuid, args.allow_shared_gpu, cpu=uuid is None)
    frames, cutoffs = load_targets(args.check, args.targets)
    if args.check:
        with TemporaryDirectory(prefix="p3_ir_detail_check_") as temp:
            run(Path(temp), frames, cutoffs["B"], uuid)
        return
    prefix = "p3_ir_detail_all_" if args.targets == "all" else "p3_ir_detail_"
    output = Path(mkdtemp(prefix=prefix, dir=BASE))
    print(f"Output directory: {output}", flush=True)
    run(output, frames, cutoffs["B"], uuid)
    print(f"Completed: {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
